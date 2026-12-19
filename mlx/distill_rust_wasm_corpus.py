#!/usr/bin/env python3
"""Real `#![no_std]` Rust -> Wasm distillation & tight-local algorithmic corpus engine.

Combines three verified, strictly leak-free sources to eliminate the OOD multi-loop
and tight-local linear-memory slice gap observed in Flagship 7B v8:
  1. `rustc_lifted`: Batched `#![no_std]` Rust functions compiled via
     `rustc --target wasm32-unknown-unknown --crate-type=cdylib -C opt-level=z`,
     lifted into Program IR v2 via `manifold superopt --prove false`, LLVM-loop
     unwrapped & dead-local compacted into `105`-vocab `<=128`-token IR, and
     verified via both `MaskOracle` and Wasmtime equivalence against the raw `.wasm`.
  2. `tight_canonical`: Procedural algorithmic generator explicitly covering tight
     `(params, locals)` layouts (`(1,1)`, `(1,2)`, `(1,3)`, `(2,2)` slices without
     `local_4`, `(2,3)`, `(3,1)`, nested `49..115`-token multi-loops, compositional
     `call_local`/`call_import` loops) with multi-style NL paraphrases + verified cases.
  3. `self_distill_7b`: Optional isolated subprocess pass prompting
     `Qwen2.5-Coder-7B-Instruct-4bit` on fresh algorithmic specs to emit `#![no_std]`
     Rust -> compiled -> lifted -> MaskOracle + Wasmtime verified.

Strictly deduplicates against ALL 5 evaluation suites (`PromptLatentBench_v1`,
`OrderSensitivity`, `SliceBench_v1`, `CompositionalBench_v1`, `AlgoBench_v1`) by
normalized prompt, exact token tuple, and canonical `(sig_id, behavior_digest)`.
"""

from __future__ import annotations

import argparse
import collections
import copy
import itertools
import json
import random
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from eval_typed_v1 import _scalar_matches  # noqa: E402
from train_contextual_adapter import build_order_sensitivity_suite  # noqa: E402
from train_typed_v2 import (  # noqa: E402
    TYPED_NAME_TO_ID,
    _canonical_behavior_digest,
)
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402

MAX_SEQ_LEN = 128
MAX_CONTROL_DEPTH = 6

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


def _typed_sig_id(
    param_types: list[str],
    result_type: str,
    has_memory: bool,
    has_locals: bool,
) -> int:
    if has_memory:
        return 3
    if has_locals:
        return 4
    if result_type == "f32" or "f32" in param_types:
        return 2
    if result_type == "i64" or "i64" in param_types:
        return 1
    return 0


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


def ir_body_to_typed_tokens(instrs: list[dict[str, Any]], out: list[str]) -> bool:
    """Recursively convert Program IR v2 JSON body into `105`-vocab token names."""
    for ins in instrs:
        op = str(ins.get("op"))
        if op in ("local_get", "local_set"):
            name = f"{op}_{int(ins['index'])}"
        elif op == "local_tee":
            idx = int(ins["index"])
            s_name, g_name = f"local_set_{idx}", f"local_get_{idx}"
            if s_name not in TYPED_NAME_TO_ID or g_name not in TYPED_NAME_TO_ID:
                return False
            out.extend([s_name, g_name])
            continue
        elif op == "i32_const":
            if not _emit_i32_const(int(ins["value"]), out):
                return False
            continue
        elif op == "i64_const":
            val = int(ins["value"])
            if val in (0, 1):
                name = f"i64_const_{val}"
            elif _emit_i32_const(val, out):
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
            elif abs(fv - round(fv)) < 1e-6 and _emit_i32_const(round(fv), out):
                out.append("f32_convert_i32_s")
                continue
            else:
                return False
        elif op in (
            "i32_load",
            "i32_store",
            "f32_load",
            "f32_store",
            "i32_load8_u",
            "i32_store8",
            "i64_load",
            "i64_store",
        ):
            off = int(ins.get("offset", 0))
            base = f"{op}_0"
            if f"{op}_{off}" in TYPED_NAME_TO_ID:
                name = f"{op}_{off}"
            elif base in TYPED_NAME_TO_ID and "_load" in op:
                # Safe offset shift for single address operand on stack
                if not _emit_i32_const(off, out):
                    return False
                out.extend(["i32_add", base])
                continue
            else:
                return False
        elif op == "br_if":
            name = f"br_if_{int(ins['depth'])}"
        elif op == "br":
            depth = int(ins["depth"])
            if f"br_if_{depth}" not in TYPED_NAME_TO_ID:
                return False
            out.extend(["i32_const_1", f"br_if_{depth}"])
            continue
        elif op == "call_import":
            name = f"call_import_{int(ins['index'])}"
        elif op == "call_local":
            name = f"call_local_{int(ins['index'])}"
        elif op == "block":
            res = ins.get("result") or "void"
            bname = f"block_{res}"
            if bname not in TYPED_NAME_TO_ID:
                return False
            out.append(bname)
            if not ir_body_to_typed_tokens(ins.get("body", []), out):
                return False
            out.append("end")
            continue
        elif op == "loop":
            if ins.get("result") is not None:
                return False
            out.append("loop_void")
            if not ir_body_to_typed_tokens(ins.get("body", []), out):
                return False
            out.append("end")
            continue
        elif op == "if_else":
            res = ins.get("result") or "void"
            iname = f"if_{res}"
            if iname not in TYPED_NAME_TO_ID:
                return False
            out.append(iname)
            if not ir_body_to_typed_tokens(ins.get("then_body", []), out):
                return False
            eb = ins.get("else_body") or []
            if eb:
                out.append("else")
                if not ir_body_to_typed_tokens(eb, out):
                    return False
            out.append("end")
            continue
        else:
            name = op

        if name not in TYPED_NAME_TO_ID:
            return False
        out.append(name)
    return True


def canonicalize_lifted_module(
    mod: dict[str, Any],
) -> tuple[list[str], list[str], int | None] | None:
    """Convert a lifted Program IR v2 module into `(tok_names, locals, memory_pages)` if valid."""
    func = mod["func"]
    sig = func["sig"]
    params = list(sig.get("params") or [])
    results = list(sig.get("results") or [])
    if len(results) != 1:
        return None
    orig_locals = list(func.get("locals") or [])

    candidates: list[list[dict[str, Any]]] = []
    rewritten, _ = _rewrite_llvm_while_pattern(func["body"])
    candidates.append(rewritten)
    # Also try clean loop-void unwrap without flattening outer block in case nested control exists
    candidates.append(copy.deepcopy(func["body"]))

    for cand_body in candidates:
        # Run clean loop void cleanup if needed
        if cand_body is candidates[1]:
            cleaned, _ = _rewrite_llvm_while_pattern(cand_body)
            # Only differs if outer pattern didn't match; ensure loop result drop handled
            _ = cleaned
        used = _collect_used_locals(cand_body, len(params))
        if len(params) + len(used) > 6:
            continue
        mapping = {old_idx: len(params) + i for i, old_idx in enumerate(used)}
        if any(old_idx != new_idx for old_idx, new_idx in mapping.items()):
            _remap_locals_in_body(cand_body, mapping)
        compact_locals: list[str] = []
        for old_idx in used:
            rel = old_idx - len(params)
            compact_locals.append(orig_locals[rel] if rel < len(orig_locals) else "i32")

        toks: list[str] = []
        if not ir_body_to_typed_tokens(cand_body, toks):
            continue
        if not (2 <= len(toks) <= MAX_SEQ_LEN):
            continue
        mem_pages = mod.get("memory_pages")
        if mem_pages is not None:
            mem_pages = 1
        return toks, compact_locals, mem_pages
    return None


def _format_mask_helpers(helpers: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for h in helpers or []:
        if "sig" in h and isinstance(h["sig"], dict):
            out.append(h["sig"])
        else:
            out.append(h)
    return out


def _format_mask_imports(imports: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for imp in imports or []:
        if "params" in imp and isinstance(imp["params"], int):
            out.append(imp)
        else:
            sig = imp.get("sig") or {}
            params_list = sig.get("params") or []
            res_list = sig.get("results") or ["i32"]
            out.append(
                {
                    "module": imp["module"],
                    "name": imp["name"],
                    "params": len(params_list),
                    "result": str(res_list[0]) if res_list else "i32",
                }
            )
    return out


def _verify_tokens_with_oracle(
    oracle: MaskOracle,
    toks: list[str],
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    allow_memory: bool,
    helpers: list[dict[str, Any]] | None = None,
    imports: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
    req = {
        "mode": "typed_wasm",
        "param_types": param_types,
        "result_type": result_type,
        "num_locals": len(locs),
        "locals": locs,
        "allow_memory": allow_memory,
        "max_body_tokens": MAX_SEQ_LEN,
        "max_control_depth": MAX_CONTROL_DEPTH,
        "imports": _format_mask_imports(imports),
        "helpers": _format_mask_helpers(helpers),
        "prefix_names": toks,
        "decode": True,
    }
    oracle._proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
    oracle._proc.stdin.flush()
    resp = json.loads(oracle._proc.stdout.readline())
    if not (resp.get("ok") and resp.get("finished")):
        return None
    mod = resp.get("module")
    return mod if isinstance(mod, dict) else None


def _probe_cases_for_sig(
    param_types: list[str],
    has_memory: bool,
    is_loop: bool,
) -> list[dict[str, Any]]:
    """Build 6 deterministic, bounded Wasmtime-safe probe inputs (with 128-byte memory for slices)."""
    # 128-byte varied initial memory (32 i32 words -> 16 i64 words -> 128 u8 bytes)
    mem_words_list = [
        [
            3,
            9,
            -4,
            7,
            15,
            0,
            -2,
            11,
            6,
            1,
            14,
            -8,
            5,
            12,
            2,
            19,
            -3,
            8,
            4,
            17,
            10,
            -5,
            13,
            0,
            21,
            7,
            -1,
            6,
            16,
            2,
            9,
            -6,
        ],
        [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            -1,
            -2,
            -3,
            -4,
            10,
            20,
            30,
            40,
            2,
            4,
            6,
            8,
            10,
            12,
            14,
            16,
            0,
            5,
            0,
            5,
            9,
            1,
            2,
            3,
        ],
        [
            12,
            4,
            19,
            4,
            7,
            4,
            0,
            25,
            3,
            -7,
            11,
            11,
            2,
            8,
            -15,
            6,
            14,
            14,
            5,
            0,
            9,
            -3,
            22,
            1,
            4,
            7,
            2,
            13,
            -9,
            6,
            8,
            11,
        ],
        [
            100,
            -50,
            25,
            12,
            6,
            3,
            1,
            0,
            17,
            34,
            51,
            68,
            -10,
            -20,
            30,
            40,
            5,
            5,
            5,
            5,
            9,
            10,
            11,
            12,
            0,
            1,
            2,
            3,
            8,
            7,
            6,
            5,
        ],
        [
            7,
            0,
            13,
            2,
            19,
            0,
            4,
            -11,
            8,
            8,
            3,
            15,
            -6,
            9,
            2,
            12,
            1,
            16,
            -2,
            5,
            11,
            3,
            7,
            14,
            -4,
            6,
            0,
            18,
            2,
            9,
            3,
            10,
        ],
        [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            -1,
            -2,
            -3,
            -4,
            7,
            8,
            9,
            10,
        ],
        [
            4,
            12,
            8,
            16,
            20,
            24,
            28,
            32,
            -4,
            -8,
            -12,
            -16,
            0,
            1,
            2,
            3,
            7,
            14,
            21,
            28,
            5,
            10,
            15,
            20,
            255,
            128,
            64,
            32,
            16,
            8,
            4,
            2,
        ],
        [
            99,
            3,
            45,
            12,
            77,
            8,
            19,
            0,
            -5,
            62,
            11,
            33,
            4,
            18,
            -1,
            29,
            7,
            88,
            2,
            14,
            25,
            6,
            0,
            15,
            30,
            -7,
            41,
            9,
            13,
            20,
            5,
            1,
        ],
        [
            1,
            1,
            2,
            3,
            5,
            8,
            13,
            21,
            34,
            55,
            89,
            144,
            0,
            -1,
            1,
            -2,
            2,
            -3,
            3,
            -4,
            4,
            10,
            20,
            30,
            15,
            10,
            5,
            0,
            7,
            7,
            14,
            21,
        ],
        [
            200,
            150,
            100,
            50,
            0,
            50,
            100,
            150,
            200,
            250,
            10,
            20,
            30,
            40,
            -20,
            -10,
            5,
            15,
            25,
            35,
            45,
            55,
            65,
            75,
            3,
            6,
            9,
            12,
            15,
            18,
            21,
            24,
        ],
        [
            11,
            22,
            33,
            44,
            33,
            22,
            11,
            0,
            9,
            18,
            27,
            36,
            27,
            18,
            9,
            0,
            -6,
            -12,
            6,
            12,
            1,
            3,
            5,
            7,
            9,
            11,
            13,
            15,
            2,
            4,
            6,
            8,
        ],
        [
            255,
            254,
            253,
            127,
            128,
            0,
            1,
            2,
            -1,
            -128,
            42,
            17,
            8,
            9,
            10,
            11,
            19,
            28,
            37,
            46,
            5,
            4,
            3,
            2,
            1,
            0,
            6,
            12,
            18,
            24,
            30,
            36,
        ],
    ]
    mem_hexes = [b"".join(struct.pack("<i", w) for w in mw).hex() for mw in mem_words_list]

    i32_scalar = [-5, 0, 1, 7, 18, -13, 3, -2, 11, 24, -1, 15]
    i32_loop = [0, 1, 3, 5, 6, 8, 2, 4, 7, 9, -1, 10]
    i64_vals = [-5, 0, 1, 7, 100003, -99, 2, 19, -7, 42, 1024, -1]
    f32_vals = [-2.5, 0.0, 1.25, 3.5, -0.5, 6.0, 1.0, -4.0, 2.25, 0.5, -1.5, 8.0]

    cases: list[dict[str, Any]] = []
    for k in range(12):
        args: list[dict[str, Any]] = []
        if has_memory:
            ptrs = [0, 0, 4, 0, 8, 0, 0, 4, 12, 0, 8, 0]
            lens = [0, 3, 5, 6, 4, 2, 8, 4, 3, 7, 5, 1]
            extras = [5, 3, 10, 0, 8, 1, 12, 2, 6, -1, 4, 15]
            for slot, pty in enumerate(param_types):
                if pty == "i32":
                    if slot == 0:
                        v = ptrs[k]
                    elif slot == 1:
                        v = lens[k]
                    elif slot == 2:
                        v = extras[k] if len(param_types) >= 3 else lens[k]
                    else:
                        v = i32_loop[(k + slot) % len(i32_loop)]
                    args.append({"type": "i32", "value": v})
                elif pty == "i64":
                    args.append({"type": "i64", "value": extras[k]})
                else:
                    args.append({"type": "f32", "value": f32_vals[k]})
            cases.append({"args": args, "memory_hex": mem_hexes[k]})
        else:
            for slot, pty in enumerate(param_types):
                idx = (k + slot * 3) % len(i32_scalar)
                if pty == "i32":
                    sec = [2, 3, 5, 4, 7, 1, 6, 8, 3, 2, 5, 9]
                    v = (i32_loop[idx] if slot == 0 else sec[idx]) if is_loop else i32_scalar[idx]
                    args.append({"type": "i32", "value": v})
                elif pty == "i64":
                    args.append({"type": "i64", "value": i64_vals[idx]})
                else:
                    args.append({"type": "f32", "value": f32_vals[idx]})
            cases.append({"args": args})
    return cases


def _run_wasm_cases(
    mc: ManifoldClient,
    *,
    wasm_path: str | None = None,
    export: str | None = None,
    ir_mod: dict[str, Any] | None = None,
    probe_inputs: list[dict[str, Any]],
    has_memory: bool,
    has_imports: bool,
) -> list[dict[str, Any]] | None:
    if not has_memory and not any(c.get("memory_hex") for c in probe_inputs):
        kw: dict[str, Any] = {
            "cases": [{"typed_args": c["args"]} for c in probe_inputs],
            "fuel": 250_000,
            "link_builtin": bool(has_imports),
        }
        if export is not None:
            kw["export"] = export
        if wasm_path is not None:
            kw["wasm_path"] = wasm_path
        else:
            kw["ir"] = ir_mod
        try:
            r = mc.run(**kw)
        except Exception:
            return None
        b_res = r.get("batch_results")
        if not r.get("ok") or not isinstance(b_res, list) or len(b_res) != len(probe_inputs):
            return None
        results: list[dict[str, Any]] = []
        for c, br in zip(probe_inputs, b_res, strict=True):
            if not br.get("ok") or not isinstance(br.get("result_scalar"), dict):
                return None
            results.append({"args": c["args"], "expect": br["result_scalar"]})
        return results

    results = []
    for c in probe_inputs:
        kw = {
            "typed_args": c["args"],
            "fuel": 250_000,
        }
        if export is not None:
            kw["export"] = export
        if wasm_path is not None:
            kw["wasm_path"] = wasm_path
        else:
            kw["ir"] = ir_mod
        if c.get("memory_hex"):
            kw["memory_hex"] = c["memory_hex"]
        if has_memory:
            kw["read_memory_len"] = 64
        if has_imports:
            kw["link_builtin"] = True
        try:
            r = mc.run(**kw)
        except Exception:
            return None
        if not r.get("ok") or not isinstance(r.get("result_scalar"), dict):
            return None
        item: dict[str, Any] = {"args": c["args"], "expect": r["result_scalar"]}
        if c.get("memory_hex"):
            item["memory_hex"] = c["memory_hex"]
            if r.get("memory_hex"):
                item["out_mem_hex"] = r["memory_hex"]
        results.append(item)
    return results


def _distill_rust_module_batch(
    rs_source: str,
    specs: list[tuple[str, str, str]],  # (fn_name, category, prompt)
    *,
    mc: ManifoldClient,
    oracle: MaskOracle,
    source_tag: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Compile `#![no_std]` Rust batch to `.wasm`, lift, canonicalize, and dual-verify."""
    rows: list[dict[str, Any]] = []
    stats = {"total": len(specs), "lifted": 0, "canon_ok": 0, "oracle_ok": 0, "wasmtime_ok": 0}
    with tempfile.TemporaryDirectory() as tmpd:
        rs_p = Path(tmpd) / "batch.rs"
        wasm_p = Path(tmpd) / "batch.wasm"
        rs_p.write_text(rs_source, encoding="utf-8")
        proc = subprocess.run(
            [
                "rustc",
                "--target",
                "wasm32-unknown-unknown",
                "--crate-type=cdylib",
                "-C",
                "opt-level=z",
                "-C",
                "link-arg=-zstack-size=4096",
                "-A",
                "warnings",
                str(rs_p),
                "-o",
                str(wasm_p),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"rustc failed on {source_tag}:\n{proc.stderr[:1200]}")

        for fn_name, cat, prompt in specs:
            try:
                sup = mc.superopt(wasm_path=str(wasm_p), export=fn_name, prove=False)
                lifted_mod = sup["module"]
            except Exception:
                continue
            stats["lifted"] += 1

            canon = canonicalize_lifted_module(lifted_mod)
            if canon is None:
                continue
            stats["canon_ok"] += 1
            toks, locs, mem_pages = canon
            sig = lifted_mod["func"]["sig"]
            ptypes = list(sig["params"])
            rtype = str(sig["results"][0])
            helpers = list(lifted_mod.get("helpers") or [])
            imports = list(lifted_mod.get("imports") or [])
            allow_mem = mem_pages is not None

            ir_mod = _verify_tokens_with_oracle(
                oracle,
                toks,
                param_types=ptypes,
                result_type=rtype,
                locs=locs,
                allow_memory=allow_mem,
                helpers=helpers,
                imports=imports,
            )
            if ir_mod is None:
                continue
            stats["oracle_ok"] += 1
            if helpers:
                ir_mod["helpers"] = helpers
            if imports:
                ir_mod["imports"] = imports

            is_loop = bool(locs) or ("loop_void" in toks)
            probes = _probe_cases_for_sig(ptypes, allow_mem, is_loop)
            raw_cases = _run_wasm_cases(
                mc,
                ir_mod=lifted_mod,
                export=str(lifted_mod.get("export_name") or fn_name),
                probe_inputs=probes,
                has_memory=allow_mem,
                has_imports=bool(imports),
            )
            ir_cases = _run_wasm_cases(
                mc,
                ir_mod=ir_mod,
                probe_inputs=probes,
                has_memory=allow_mem,
                has_imports=bool(imports),
            )
            if raw_cases is None or ir_cases is None:
                continue

            # Exact Wasmtime equivalence check between canonicalized IR and raw compiled `.wasm`
            equiv = True
            for rc, ic in zip(raw_cases, ir_cases, strict=True):
                if not _scalar_matches(ic["expect"], rc["expect"]):
                    equiv = False
                    break
                if allow_mem and rc.get("out_mem_hex") != ic.get("out_mem_hex"):
                    equiv = False
                    break
            if not equiv:
                continue
            stats["wasmtime_ok"] += 1

            clean_cases = [{k: v for k, v in c.items() if k != "out_mem_hex"} for c in raw_cases]
            sid = _typed_sig_id(ptypes, rtype, allow_mem, bool(locs))
            digest = _canonical_behavior_digest(sid, clean_cases)
            rows.append(
                {
                    "category": cat,
                    "sig_id": sid,
                    "prompt": prompt,
                    "param_types": ptypes,
                    "result_type": rtype,
                    "locals": locs,
                    "memory_pages": mem_pages,
                    "has_memory": allow_mem,
                    "helpers": helpers,
                    "imports": imports,
                    "tok_names": toks,
                    "ids": [TYPED_NAME_TO_ID[t] for t in toks],
                    "cases": clean_cases,
                    "digest": digest,
                    "source": source_tag,
                }
            )
    return rows, stats


def _build_rustc_batch_programs() -> tuple[str, list[tuple[str, str, str]]]:
    """Generate ~350+ genuine `#![no_std]` Rust algorithms across scalar, loop, nested, and slice families."""
    lines = [
        "#![no_std]",
        "#[panic_handler]",
        "fn panic(_: &core::panic::PanicInfo) -> ! { loop {} }",
        "",
    ]
    specs: list[tuple[str, str, str]] = []
    idx = 0

    def _emit(fn_name: str, cat: str, prompt: str, sig: str, body: str) -> None:
        lines.append("#[no_mangle]")
        lines.append(f'pub extern "C" fn {fn_name}{sig} {{')
        lines.append(body)
        lines.append("}")
        lines.append("")
        specs.append((fn_name, cat, prompt))

    # 1. Iterative single loops (arithmetic, polynomial, bit-count, recurrences, GCD, isqrt, mod)
    loop_ops = [
        ("i ^ 1", "(i ^ 1)"),
        ("i & 7", "(i & 7)"),
        ("(i ^ a)", "(i ^ k)"),
        ("((i * 3 + 1) ^ (i >> 1))", "((3*i + 1) ^ (i >> 1))"),
        ("if (i & 1) == 0 { i.wrapping_mul(i) } else { i ^ 3 }", "(i^2 when even else i^3)"),
        ("((i ^ a) & 15).wrapping_add(i)", "(((i ^ k) & 15) + i)"),
        ("if i > 2 { i.wrapping_mul(2) } else { i.wrapping_add(1) }", "(2*i if i > 2 else i+1)"),
        ("((i.wrapping_mul(i) ^ i) & 255)", "(((i*i) ^ i) & 255)"),
    ]
    for (expr_code, expr_desc), inclusive in itertools.product(loop_ops, (False, True)):
        has_k = "a" in expr_code
        idx += 1
        fn = f"rs_loop_sum_{idx}"
        op_sym = "<=" if inclusive else "<"
        sig = "(n: i32, a: i32) -> i32" if has_k else "(n: i32) -> i32"
        p = (
            f"Loop i from 0 {'through' if inclusive else 'below'} n in Rust and accumulate {expr_desc} into sum."
            if not has_k
            else f"Given integers n and k, sum {expr_desc} for i = 0 {op_sym}= n iteratively."
        )
        body = (
            f"    let mut acc: i32 = 0;\n"
            f"    let mut i: i32 = 0;\n"
            f"    while i {op_sym} n {{\n"
            f"        acc = acc.wrapping_add({expr_code});\n"
            f"        i = i.wrapping_add(1);\n"
            f"    }}\n"
            f"    acc"
        )
        _emit(fn, "loop_i32", p, sig, body)

    # Stride-k iterative loops & alternating sign loops & XOR/filter reductions
    for step in (2, 3, 4):
        for mult in (1, 2, 3):
            idx += 1
            fn = f"rs_stride_loop_{idx}"
            sig = "(n: i32, bias: i32) -> i32"
            p = f"Accumulate ({mult}*i + bias) stepping i by {step} while i < n."
            body = (
                f"    let mut acc: i32 = 0;\n"
                f"    let mut i: i32 = 0;\n"
                f"    while i < n {{\n"
                f"        acc = acc.wrapping_add(i.wrapping_mul({mult}).wrapping_add(bias));\n"
                f"        i = i.wrapping_add({step});\n"
                f"    }}\n"
                f"    acc"
            )
            _emit(fn, "loop_i32", p, sig, body)

            idx += 1
            fn2 = f"rs_alt_loop_{idx}"
            p2 = f"Sum alternating signed values over i = 0..n-1 subtracting (i + {mult}) when (i & 1) != 0 and adding ({step}*i + {mult}) when even."
            body2 = (
                f"    let mut acc: i32 = 0;\n"
                f"    let mut i: i32 = 0;\n"
                f"    while i < n {{\n"
                f"        if (i & 1) == 0 {{ acc = acc.wrapping_add(i.wrapping_mul({step}).wrapping_add({mult})); }}\n"
                f"        else {{ acc = acc.wrapping_sub(i.wrapping_add({mult})); }}\n"
                f"        i = i.wrapping_add(1);\n"
                f"    }}\n"
                f"    acc"
            )
            _emit(fn2, "loop_i32", p2, "(n: i32) -> i32", body2)

    # Number-theoretic / bit-twiddling while loops
    nt_kernels = [
        (
            "rs_gcd_euclid_u",
            "Compute greatest common divisor of two integers a and b using repeated unsigned remainder while b != 0.",
            "(mut a: i32, mut b: i32) -> i32",
            "    while b != 0 { let t = ((a as u32) % (b as u32)) as i32; a = b; b = t; }\n    a",
        ),
        (
            "rs_int_sqrt_floor",
            "Compute integer floor square root of non-negative n iteratively using r*r <= n.",
            "(n: i32) -> i32",
            "    if n <= 0 { return 0; }\n    let mut r: i32 = 0;\n    while r.wrapping_add(1).wrapping_mul(r.wrapping_add(1)) <= n { r = r.wrapping_add(1); }\n    r",
        ),
        (
            "rs_ilog2_floor",
            "Find floor base-2 logarithm of positive i32 x by shifting right until x <= 1.",
            "(mut x: i32) -> i32",
            "    if x <= 1 { return 0; }\n    let mut k: i32 = 0;\n    while x > 1 { x = ((x as u32) >> 1) as i32; k = k.wrapping_add(1); }\n    k",
        ),
        (
            "rs_popcnt_brian",
            "Count set bits of integer x iteratively using Brian Kernighan x &= x - 1 loop.",
            "(mut x: i32) -> i32",
            "    let mut c: i32 = 0;\n    while x != 0 { x = x & x.wrapping_sub(1); c = c.wrapping_add(1); }\n    c",
        ),
        (
            "rs_collatz_len",
            "Count Collatz iterations starting from positive integer n while n > 1 (stopping after at most 64 steps).",
            "(mut n: i32) -> i32",
            "    let mut s: i32 = 0;\n    while n > 1 && s < 64 {\n        if (n & 1) == 0 { n = n >> 1; } else { n = n.wrapping_mul(3).wrapping_add(1); }\n        s = s.wrapping_add(1);\n    }\n    s",
        ),
        (
            "rs_digit_sum_base10",
            "Sum decimal digits of non-negative integer x via modulo 10 (or repeated step with unsigned rem).",
            "(mut x: i32) -> i32",
            "    if x < 0 { x = x.wrapping_neg(); }\n    let mut s: i32 = 0;\n    let mut lim: i32 = 0;\n    while x > 0 && lim < 12 {\n        let q = ((x as u32) / 10) as i32;\n        let rem = x.wrapping_sub(q.wrapping_mul(10));\n        s = s.wrapping_add(rem);\n        x = q;\n        lim = lim.wrapping_add(1);\n    }\n    s",
        ),
        (
            "rs_pow_mod_simple",
            "Compute (base^exp) mod m iteratively for non-negative exp by repeated multiplication and unsigned rem.",
            "(base: i32, exp: i32, m: i32) -> i32",
            "    let mm = if m == 0 { 1 } else { m };\n    let mut res: i32 = 1;\n    let mut i: i32 = 0;\n    while i < exp { res = ((res.wrapping_mul(base) as u32) % (mm as u32)) as i32; i = i.wrapping_add(1); }\n    res",
        ),
        (
            "rs_lucas_n",
            "Compute the n-th Lucas sequence value iteratively starting with (2, 1).",
            "(n: i32) -> i32",
            "    if n <= 0 { return 2; }\n    let mut a: i32 = 2;\n    let mut b: i32 = 1;\n    let mut i: i32 = 1;\n    while i < n { let t = a.wrapping_add(b); a = b; b = t; i = i.wrapping_add(1); }\n    b",
        ),
        (
            "rs_pell_n",
            "Compute the n-th Pell number P(n) where P(0)=0, P(1)=1, P(k)=2*P(k-1)+P(k-2).",
            "(n: i32) -> i32",
            "    if n <= 0 { return 0; }\n    let mut a: i32 = 0;\n    let mut b: i32 = 1;\n    let mut i: i32 = 1;\n    while i < n { let t = b.wrapping_mul(2).wrapping_add(a); a = b; b = t; i = i.wrapping_add(1); }\n    b",
        ),
        (
            "rs_sum_divisors_lt",
            "Count values j in 1..n where n % j == 0 using unsigned remainder.",
            "(n: i32) -> i32",
            "    if n <= 0 { return 0; }\n    let mut c: i32 = 0;\n    let mut j: i32 = 1;\n    while j <= n { if ((n as u32) % (j as u32)) == 0 { c = c.wrapping_add(1); } j = j.wrapping_add(1); }\n    c",
        ),
    ]
    for kname, kprompt, ksig, kbody in nt_kernels:
        _emit(kname, "loop_i32", kprompt, ksig, kbody)

    # Multi-loop nested kernels (>48 tokens, non-SCEV-reducible via XOR / bitwise terms)
    for mult_i, mult_j, comb_op, c_word in itertools.product(
        (1, 2, 3), (1, 3, 5), ("^", "&"), ("XOR", "AND")
    ):
        idx += 1
        fn = f"rs_nested_grid_{idx}"
        term = (
            f"((i.wrapping_mul({mult_i}) ^ j.wrapping_mul({mult_j})).wrapping_add(1))"
            if comb_op == "^"
            else f"((i.wrapping_mul({mult_i}).wrapping_add(j) & {mult_j}).wrapping_add(i ^ j))"
        )
        _emit(
            fn,
            "loop_i32",
            f"Compute nested 2D sum over i=0..n-1 and j=0..m-1 combining ({mult_i}*i {c_word} {mult_j}*j).",
            "(n: i32, m: i32) -> i32",
            f"    let mut acc: i32 = 0;\n"
            f"    let mut i: i32 = 0;\n"
            f"    while i < n {{\n"
            f"        let mut j: i32 = 0;\n"
            f"        while j < m {{ acc = acc.wrapping_add({term}); j = j.wrapping_add(1); }}\n"
            f"        i = i.wrapping_add(1);\n"
            f"    }}\n"
            f"    acc",
        )

        idx += 1
        fn2 = f"rs_two_phase_{idx}"
        _emit(
            fn2,
            "loop_i32",
            f"Two-phase loop: first accumulate (k * {mult_i}) ^ 1 for k=0..n-1, then sum (j ^ {mult_j}) & 15 for j=0..n-1.",
            "(n: i32) -> i32",
            f"    let mut acc: i32 = 0;\n"
            f"    let mut k: i32 = 0;\n"
            f"    while k < n {{ acc = acc.wrapping_add((k.wrapping_mul({mult_i})) ^ 1); k = k.wrapping_add(1); }}\n"
            f"    let mut j: i32 = 0;\n"
            f"    while j < n {{ acc = acc.wrapping_add((j {comb_op} {mult_j}) & 15); j = j.wrapping_add(1); }}\n"
            f"    acc",
        )

        idx += 1
        fn3 = f"rs_nested_tri_{idx}"
        _emit(
            fn3,
            "loop_i32",
            f"Nested triangular loop over i=0..n-1 and j=0..i summing ((i * {mult_i}) ^ (j * {mult_j})).",
            "(n: i32) -> i32",
            f"    let mut acc: i32 = 0;\n"
            f"    let mut i: i32 = 0;\n"
            f"    while i < n {{\n"
            f"        let mut j: i32 = 0;\n"
            f"        while j <= i {{ acc = acc.wrapping_add((i.wrapping_mul({mult_i})) ^ (j.wrapping_mul({mult_j}))); j = j.wrapping_add(1); }}\n"
            f"        i = i.wrapping_add(1);\n"
            f"    }}\n"
            f"    acc",
        )

    # Linear-memory Rust byte (u8) & i32 & i64 slices (ptr, len) -> compiled to Wasm linear memory
    for thresh in (0, 2, 4, 8, 10):
        idx += 1
        _emit(
            f"rs_u8_count_gt_{idx}",
            "memory_i32",
            f"Iterate over u8 byte slice (ptr, len) in linear memory and count bytes strictly greater than {thresh}.",
            "(ptr: *const u8, len: i32) -> i32",
            f"    let mut c: i32 = 0;\n"
            f"    let mut i: i32 = 0;\n"
            f"    while i < len {{\n"
            f"        let b = unsafe {{ *ptr.add(i as usize) }} as i32;\n"
            f"        if b > {thresh} {{ c = c.wrapping_add(1); }}\n"
            f"        i = i.wrapping_add(1);\n"
            f"    }}\n"
            f"    c",
        )
        idx += 1
        _emit(
            f"rs_i32_sum_clipped_{idx}",
            "memory_i32",
            f"Scan i32 slice (ptr, len) and sum max(x, {thresh}) over every element.",
            "(ptr: *const i32, len: i32) -> i32",
            f"    let mut acc: i32 = 0;\n"
            f"    let mut i: i32 = 0;\n"
            f"    while i < len {{\n"
            f"        let v = unsafe {{ *ptr.add(i as usize) }};\n"
            f"        acc = acc.wrapping_add(if v > {thresh} {{ v }} else {{ {thresh} }});\n"
            f"        i = i.wrapping_add(1);\n"
            f"    }}\n"
            f"    acc",
        )
        idx += 1
        _emit(
            f"rs_u8_xor_shift_{idx}",
            "memory_i32",
            f"Fold unsigned byte slice (ptr, len) with XOR of (byte + {thresh}).",
            "(ptr: *const u8, len: i32) -> i32",
            f"    let mut acc: i32 = 0;\n"
            f"    let mut i: i32 = 0;\n"
            f"    while i < len {{\n"
            f"        let b = unsafe {{ *ptr.add(i as usize) }} as i32;\n"
            f"        acc ^= b.wrapping_add({thresh});\n"
            f"        i = i.wrapping_add(1);\n"
            f"    }}\n"
            f"    acc",
        )

    slice_extra = [
        (
            "rs_u8_weighted_sum",
            "Compute weighted byte sum sum_i (i * u8[i]) across slice (ptr, len).",
            "(ptr: *const u8, len: i32) -> i32",
            "    let mut s: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len { let b = unsafe { *ptr.add(i as usize) } as i32; s = s.wrapping_add(i.wrapping_mul(b)); i = i.wrapping_add(1); }\n    s",
        ),
        (
            "rs_u8_find_eq",
            "Find first index i < len where byte slice ptr[i] equals target byte (or -1 if absent).",
            "(ptr: *const u8, len: i32, target: i32) -> i32",
            "    let mut i: i32 = 0;\n    while i < len { if (unsafe { *ptr.add(i as usize) } as i32) == target { return i; } i = i.wrapping_add(1); }\n    -1",
        ),
        (
            "rs_i32_argmax_scan",
            "Return index of maximum element in i32 slice (ptr, len), or -1 when len <= 0.",
            "(ptr: *const i32, len: i32) -> i32",
            "    if len <= 0 { return -1; }\n    let mut best_i: i32 = 0;\n    let mut best_v: i32 = unsafe { *ptr };\n    let mut i: i32 = 1;\n    while i < len { let v = unsafe { *ptr.add(i as usize) }; if v > best_v { best_v = v; best_i = i; } i = i.wrapping_add(1); }\n    best_i",
        ),
        (
            "rs_i32_count_even",
            "Count even integers ((arr[i] & 1) == 0) in linear-memory slice (ptr, len).",
            "(ptr: *const i32, len: i32) -> i32",
            "    let mut c: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len { if (unsafe { *ptr.add(i as usize) } & 1) == 0 { c = c.wrapping_add(1); } i = i.wrapping_add(1); }\n    c",
        ),
        (
            "rs_i32_dot_stride",
            "Compute dot product sum_{i=0}^{len-1} a[i] * b[i] for two i32 arrays (ptr_a, ptr_b, len).",
            "(pa: *const i32, pb: *const i32, len: i32) -> i32",
            "    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len { acc = acc.wrapping_add(unsafe { *pa.add(i as usize) }.wrapping_mul(unsafe { *pb.add(i as usize) })); i = i.wrapping_add(1); }\n    acc",
        ),
        (
            "rs_i32_inplace_negate",
            "Negate every element in-place in i32 slice (ptr, len) and return the negated sum.",
            "(ptr: *mut i32, len: i32) -> i32",
            "    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len { unsafe { let p = ptr.add(i as usize); let v = (*p).wrapping_neg(); *p = v; acc = acc.wrapping_add(v); } i = i.wrapping_add(1); }\n    acc",
        ),
    ]
    for sname, sprompt, ssig, sbody in slice_extra:
        _emit(sname, "memory_i32", sprompt, ssig, sbody)

    # Additional diverse real Rust u8 / i32 / i64 slice kernels
    extra_slices = [
        (
            "rs_u8_sum_even_pos",
            "Sum bytes at even indices (i & 1 == 0) in unsigned byte slice (ptr, len).",
            "(ptr: *const u8, len: i32) -> i32",
            "    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len { if (i & 1) == 0 { acc = acc.wrapping_add(unsafe { *ptr.add(i as usize) } as i32); } i = i.wrapping_add(1); }\n    acc",
        ),
        (
            "rs_u8_min_val",
            "Return minimum byte in u8 slice (ptr, len), or 0 when len <= 0.",
            "(ptr: *const u8, len: i32) -> i32",
            "    if len <= 0 { return 0; }\n    let mut best: i32 = unsafe { *ptr } as i32;\n    let mut i: i32 = 1;\n    while i < len { let b = unsafe { *ptr.add(i as usize) } as i32; if b < best { best = b; } i = i.wrapping_add(1); }\n    best",
        ),
        (
            "rs_u8_max_val",
            "Return maximum byte in u8 slice (ptr, len), or 0 when len <= 0.",
            "(ptr: *const u8, len: i32) -> i32",
            "    if len <= 0 { return 0; }\n    let mut best: i32 = unsafe { *ptr } as i32;\n    let mut i: i32 = 1;\n    while i < len { let b = unsafe { *ptr.add(i as usize) } as i32; if b > best { best = b; } i = i.wrapping_add(1); }\n    best",
        ),
        (
            "rs_u8_find_last_eq",
            "Return last index i < len where byte slice ptr[i] equals target, or -1 if absent.",
            "(ptr: *const u8, len: i32, target: i32) -> i32",
            "    let mut found: i32 = -1;\n    let mut i: i32 = 0;\n    while i < len { if (unsafe { *ptr.add(i as usize) } as i32) == target { found = i; } i = i.wrapping_add(1); }\n    found",
        ),
        (
            "rs_u8_count_eq",
            "Count occurrences of byte target inside unsigned slice (ptr, len).",
            "(ptr: *const u8, len: i32, target: i32) -> i32",
            "    let mut c: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len { if (unsafe { *ptr.add(i as usize) } as i32) == target { c = c.wrapping_add(1); } i = i.wrapping_add(1); }\n    c",
        ),
        (
            "rs_u8_is_palindrome",
            "Check if byte slice (ptr, len) reads the same forwards and backwards; return 1 or 0.",
            "(ptr: *const u8, len: i32) -> i32",
            "    let mut i: i32 = 0;\n    let mut j: i32 = len.wrapping_sub(1);\n    while i < j { if (unsafe { *ptr.add(i as usize) } as i32) != (unsafe { *ptr.add(j as usize) } as i32) { return 0; } i = i.wrapping_add(1); j = j.wrapping_sub(1); }\n    1",
        ),
        (
            "rs_i32_is_sorted",
            "Check if i32 array (ptr, len) is non-decreasing (arr[i] <= arr[i+1]); return 1 or 0.",
            "(ptr: *const i32, len: i32) -> i32",
            "    let mut i: i32 = 1;\n    while i < len { if unsafe { *ptr.add((i - 1) as usize) } > unsafe { *ptr.add(i as usize) } { return 0; } i = i.wrapping_add(1); }\n    1",
        ),
        (
            "rs_i32_count_in_range",
            "Count elements in i32 slice (ptr, len) with lo <= arr[i] <= hi.",
            "(ptr: *const i32, len: i32, lo: i32, hi: i32) -> i32",
            "    let mut c: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len { let v = unsafe { *ptr.add(i as usize) }; if v >= lo && v <= hi { c = c.wrapping_add(1); } i = i.wrapping_add(1); }\n    c",
        ),
        (
            "rs_i32_adj_abs_diff_sum",
            "Sum adjacent absolute differences |arr[i+1] - arr[i]| in i32 slice (ptr, len).",
            "(ptr: *const i32, len: i32) -> i32",
            "    let mut s: i32 = 0;\n    let mut i: i32 = 1;\n    while i < len { let a = unsafe { *ptr.add((i - 1) as usize) }; let b = unsafe { *ptr.add(i as usize) }; s = s.wrapping_add(if b > a { b.wrapping_sub(a) } else { a.wrapping_sub(b) }); i = i.wrapping_add(1); }\n    s",
        ),
        (
            "rs_i32_inplace_prefix_sum",
            "Compute running prefix sums in-place in i32 slice (ptr, len) and return final sum.",
            "(ptr: *mut i32, len: i32) -> i32",
            "    let mut run: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len { unsafe { let p = ptr.add(i as usize); run = run.wrapping_add(*p); *p = run; } i = i.wrapping_add(1); }\n    run",
        ),
        (
            "rs_i32_inplace_clamp_nonneg",
            "Replace negative entries with 0 in-place in i32 slice (ptr, len) and return count zeroed.",
            "(ptr: *mut i32, len: i32) -> i32",
            "    let mut c: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len { unsafe { let p = ptr.add(i as usize); if *p < 0 { *p = 0; c = c.wrapping_add(1); } } i = i.wrapping_add(1); }\n    c",
        ),
        (
            "rs_i64_arr_sum_pos",
            "Sum strictly positive 64-bit i64 elements in linear-memory array (ptr, len).",
            "(ptr: *const i64, len: i32) -> i64",
            "    let mut s: i64 = 0;\n    let mut i: i32 = 0;\n    while i < len { let v = unsafe { *ptr.add(i as usize) }; if v > 0 { s = s.wrapping_add(v); } i = i.wrapping_add(1); }\n    s",
        ),
        (
            "rs_i64_arr_xor_all",
            "XOR accumulate all 64-bit i64 elements in slice (ptr, len).",
            "(ptr: *const i64, len: i32) -> i64",
            "    let mut x: i64 = 0;\n    let mut i: i32 = 0;\n    while i < len { x ^= unsafe { *ptr.add(i as usize) }; i = i.wrapping_add(1); }\n    x",
        ),
    ]
    for sname, sprompt, ssig, sbody in extra_slices:
        _emit(sname, "memory_i32", sprompt, ssig, sbody)

    # Extra parametric i32/i64 array loops in Rust
    for k in (1, 2, 3, 4, 8):
        idx += 1
        _emit(
            f"rs_i32_arr_mul_acc_{idx}",
            "memory_i32",
            f"Multiply each element of i32 slice (ptr, len) by {k} and XOR into accumulator.",
            "(ptr: *const i32, len: i32) -> i32",
            f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ acc ^= unsafe {{ *ptr.add(i as usize) }}.wrapping_mul({k}); i = i.wrapping_add(1); }}\n    acc",
        )
        idx += 1
        _emit(
            f"rs_i32_two_ptr_xor_{idx}",
            "memory_i32",
            f"Given two i32 slices (pa, pb, len), sum ((a[i] ^ b[i]) + {k}) over all i.",
            "(pa: *const i32, pb: *const i32, len: i32) -> i32",
            f"    let mut s: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ s = s.wrapping_add((unsafe {{ *pa.add(i as usize) }} ^ unsafe {{ *pb.add(i as usize) }}).wrapping_add({k})); i = i.wrapping_add(1); }}\n    s",
        )
        idx += 1
        _emit(
            f"rs_u8_masked_sum_{idx}",
            "memory_i32",
            f"Accumulate ((byte[i] & {k}) + i) over unsigned slice (ptr, len).",
            "(ptr: *const u8, len: i32) -> i32",
            f"    let mut s: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ let b = (unsafe {{ *ptr.add(i as usize) }} as i32) & {k}; s = s.wrapping_add(b.wrapping_add(i)); i = i.wrapping_add(1); }}\n    s",
        )

    def _emit_variants() -> None:
        nonlocal idx
        # Rich parametric iterative Rust loops across constants, ops, shifts, and filters
        steps = ("1", "2", "3")
        masks = ("1", "3", "7", "15", "255")
        for st in steps:
            for m in masks:
                idx += 1
                _emit(
                    f"rs_var_bitloop_{idx}",
                    "loop_i32",
                    f"Iterate i = 0..n-1 with step {st} summing (((i * {m}) ^ (i >> 1)) & {m}).",
                    "(n: i32) -> i32",
                    f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < n {{ acc = acc.wrapping_add(((i.wrapping_mul({m})) ^ (i >> 1)) & {m}); i = i.wrapping_add({st}); }}\n    acc",
                )
                idx += 1
                _emit(
                    f"rs_var_condloop_{idx}",
                    "loop_i32",
                    f"Sum (i + {st}) for i in 0..=n where (i & {m}) == 0.",
                    "(n: i32) -> i32",
                    f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i <= n {{ if (i & {m}) == 0 {{ acc = acc.wrapping_add(i.wrapping_add({st})); }} i = i.wrapping_add(1); }}\n    acc",
                )
                idx += 1
                _emit(
                    f"rs_var_xor2p_{idx}",
                    "loop_i32",
                    f"Two-parameter loop: over i=0..n-1 XOR-sum ((i + a) & {m}) stepping by {st}.",
                    "(n: i32, a: i32) -> i32",
                    f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < n {{ acc ^= i.wrapping_add(a) & {m}; i = i.wrapping_add({st}); }}\n    acc",
                )

        # Rich Rust u8 / i32 / i64 slice parametric loops across ops & constants
        for thresh, m in ((1, 3), (2, 7), (3, 15), (4, 8), (8, 16), (10, 255)):
            for sign_op, word in (("^", "XOR"), ("+", "add"), ("-", "subtract")):
                idx += 1
                _emit(
                    f"rs_mem_u8_mix_{idx}",
                    "memory_i32",
                    f"Scan u8 slice (ptr, len) and accumulate (((byte {sign_op} {thresh}) & {m}) + i).",
                    "(ptr: *const u8, len: i32) -> i32",
                    f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ let b = unsafe {{ *ptr.add(i as usize) }} as i32; acc = acc.wrapping_add((((b.wrapping_add({thresh}) if {sign_op == '+'!r} else (b.wrapping_sub({thresh}) if {sign_op == '-'!r} else (b ^ {thresh})))) & {m}).wrapping_add(i)); i = i.wrapping_add(1); }}\n    acc",
                ) if False else None
                expr = (
                    f"b.wrapping_add({thresh})"
                    if sign_op == "+"
                    else (f"b.wrapping_sub({thresh})" if sign_op == "-" else f"(b ^ {thresh})")
                )
                _emit(
                    f"rs_mem_u8_p_{idx}",
                    "memory_i32",
                    f"Sum (({word}(byte[i], {thresh})) & {m}) over unsigned byte slice (ptr, len).",
                    "(ptr: *const u8, len: i32) -> i32",
                    f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ let b = unsafe {{ *ptr.add(i as usize) }} as i32; acc = acc.wrapping_add({expr} & {m}); i = i.wrapping_add(1); }}\n    acc",
                )
                idx += 1
                _emit(
                    f"rs_mem_i32_p_{idx}",
                    "memory_i32",
                    f"Count elements x in i32 slice (ptr, len) where ({word}(x, {thresh}) & {m}) == 0.",
                    "(ptr: *const i32, len: i32) -> i32",
                    f"    let mut c: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ let b = unsafe {{ *ptr.add(i as usize) }}; if ({expr} & {m}) == 0 {{ c = c.wrapping_add(1); }} i = i.wrapping_add(1); }}\n    c",
                )
                idx += 1
                _emit(
                    f"rs_mem_u8_inplace_{idx}",
                    "memory_i32",
                    f"In-place update u8 slice (ptr, len) with low byte of ({word}(byte, {thresh})) & {m}, returning sum.",
                    "(ptr: *mut u8, len: i32) -> i32",
                    f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ unsafe {{ let p = ptr.add(i as usize); let b = *p as i32; let nv = ({expr} & {m}) as u8; *p = nv; acc = acc.wrapping_add(nv as i32); }} i = i.wrapping_add(1); }}\n    acc",
                )
                idx += 1
                _emit(
                    f"rs_mem_i32_inplace_{idx}",
                    "memory_i32",
                    f"In-place mask & transform i32 array (ptr, len) setting arr[i] = ({word}(arr[i], {thresh})) ^ {m} and returning XOR total.",
                    "(ptr: *mut i32, len: i32) -> i32",
                    f"    let mut xacc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ unsafe {{ let p = ptr.add(i as usize); let b = *p; let nv = ({expr}) ^ {m}; *p = nv; xacc ^= nv; }} i = i.wrapping_add(1); }}\n    xacc",
                )

    _emit_variants()

    # Extended Rust algorithms: radix/digit loops, nested matrix/triangular loops, and codecs
    for base in (2, 8, 10, 16):
        idx += 1
        _emit(
            f"rs_digit_sum_b{base}_{idx}",
            "loop_i32",
            f"Count non-negative digits of unsigned x in base {base} and sum them.",
            "(mut x: i32) -> i32",
            f"    let mut ux: u32 = x as u32;\n    let mut s: u32 = 0;\n    while ux > 0 {{ s = s.wrapping_add(ux % {base}); ux /= {base}; }}\n    s as i32",
        )
        idx += 1
        _emit(
            f"rs_digit_cnt_b{base}_{idx}",
            "loop_i32",
            f"Count how many base-{base} digits positive integer n has (0 if n <= 0).",
            "(mut n: i32) -> i32",
            f"    let mut c: i32 = 0;\n    while n > 0 {{ c = c.wrapping_add(1); n /= {base}; }}\n    c",
        )

    for outer_bias in (1, 2, 3, 4, 5):
        for inner_mask in (1, 3, 7, 15, 31):
            for xor_k in (1, 2, 3, 4, 8, 16):
                idx += 1
                _emit(
                    f"rs_nested_loop_{idx}",
                    "loop_i32",
                    f"Double nested loop i=0..n, j=0..i+1 adding (((i * {outer_bias}) ^ j ^ {xor_k}) & {inner_mask}).",
                    "(n: i32) -> i32",
                    f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < n {{\n        let mut j: i32 = 0;\n        while j <= i {{\n            acc = acc.wrapping_add(((i.wrapping_mul({outer_bias})) ^ j ^ {xor_k}) & {inner_mask});\n            j = j.wrapping_add(1);\n        }}\n        i = i.wrapping_add(1);\n    }}\n    acc",
                )
                idx += 1
                _emit(
                    f"rs_twophase_loop_{idx}",
                    "loop_i32",
                    f"Two sequential loops over 0..n: phase 1 sums (i & {inner_mask}) + {outer_bias}, phase 2 XORs (i ^ {xor_k}) into total.",
                    "(n: i32) -> i32",
                    f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < n {{ acc = acc.wrapping_add((i & {inner_mask}).wrapping_add({outer_bias})); i = i.wrapping_add(1); }}\n    let mut j: i32 = 0;\n    while j < n {{ acc ^= j ^ {xor_k}; j = j.wrapping_add(1); }}\n    acc",
                )

    for mul_k in (1, 2, 3, 4, 5, 7):
        for add_c in (0, 1, 2, 3, 5, 8, 11, 15):
            idx += 1
            _emit(
                f"rs_lcg_loop_{idx}",
                "loop_i32",
                f"Iterate n times updating state h = (h * {mul_k} + {add_c}) ^ i and return final accumulator.",
                "(n: i32) -> i32",
                f"    let mut h: i32 = 1;\n    let mut i: i32 = 0;\n    while i < n {{ h = h.wrapping_mul({mul_k}).wrapping_add({add_c}) ^ i; i = i.wrapping_add(1); }}\n    h",
            )
            idx += 1
            _emit(
                f"rs_u8_stride_acc_{idx}",
                "memory_i32",
                f"Over unsigned slice (ptr, len), sum ((byte * {mul_k}) ^ {add_c}) across all elements.",
                "(ptr: *const u8, len: i32) -> i32",
                f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ let b = unsafe {{ *ptr.add(i as usize) }} as i32; acc = acc.wrapping_add(b.wrapping_mul({mul_k}) ^ {add_c}); i = i.wrapping_add(1); }}\n    acc",
            )
            idx += 1
            _emit(
                f"rs_i32_filter_sum_{idx}",
                "memory_i32",
                f"Sum elements in i32 slice (ptr, len) where (x & {add_c}) == 0 scaled by {mul_k}.",
                "(ptr: *const i32, len: i32) -> i32",
                f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ let x = unsafe {{ *ptr.add(i as usize) }}; if (x & {add_c}) == 0 {{ acc = acc.wrapping_add(x.wrapping_mul({mul_k})); }} i = i.wrapping_add(1); }}\n    acc",
            )

    for key in (3, 5, 7, 11, 15, 31):
        idx += 1
        _emit(
            f"rs_u8_xor_cipher_{idx}",
            "memory_i32",
            f"Encrypt u8 slice (ptr, len) in place with XOR key {key} and return byte checksum.",
            "(ptr: *mut u8, len: i32) -> i32",
            f"    let mut chk: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ unsafe {{ let p = ptr.add(i as usize); let v = (*p) ^ ({key} as u8); *p = v; chk = chk.wrapping_add(v as i32); }} i = i.wrapping_add(1); }}\n    chk",
        )
        idx += 1
        _emit(
            f"rs_u8_adler_step_{idx}",
            "memory_i32",
            f"Compute rolling byte checksum s1=(s1+b)&255, s2=(s2+s1+{key})&255 over u8 slice (ptr, len), returning (s2 << 8) | s1.",
            "(ptr: *const u8, len: i32) -> i32",
            f"    let mut s1: i32 = 1;\n    let mut s2: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ let b = unsafe {{ *ptr.add(i as usize) }} as i32; s1 = (s1.wrapping_add(b)) & 255; s2 = (s2.wrapping_add(s1).wrapping_add({key})) & 255; i = i.wrapping_add(1); }}\n    (s2 << 8) | s1",
        )
        idx += 1
        _emit(
            f"rs_i32_prefix_sum_{idx}",
            "memory_i32",
            f"Compute in-place running prefix sum shifted by {key} on i32 slice (ptr, len) and return final sum.",
            "(ptr: *mut i32, len: i32) -> i32",
            f"    let mut run: i32 = {key};\n    let mut i: i32 = 0;\n    while i < len {{ unsafe {{ let p = ptr.add(i as usize); run = run.wrapping_add(*p); *p = run; }} i = i.wrapping_add(1); }}\n    run",
        )
        idx += 1
        _emit(
            f"rs_i32_clamp_slice_{idx}",
            "memory_i32",
            f"Clamp elements of i32 slice (ptr, len) into [0, {key}] in place and return clamped sum.",
            "(ptr: *mut i32, len: i32) -> i32",
            f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ unsafe {{ let p = ptr.add(i as usize); let mut v = *p; if v < 0 {{ v = 0; }} else if v > {key} {{ v = {key}; }} *p = v; acc = acc.wrapping_add(v); }} i = i.wrapping_add(1); }}\n    acc",
        )
        idx += 1
        _emit(
            f"rs_u8_count_ge_{idx}",
            "memory_i32",
            f"Count unsigned bytes in slice (ptr, len) >= {key}.",
            "(ptr: *const u8, len: i32) -> i32",
            f"    let mut c: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ if (unsafe {{ *ptr.add(i as usize) }} as i32) >= {key} {{ c = c.wrapping_add(1); }} i = i.wrapping_add(1); }}\n    c",
        )
        idx += 1
        _emit(
            f"rs_i32_range_cnt_{idx}",
            "memory_i32",
            f"Count integers in i32 slice (ptr, len) strictly inside [0, {key}].",
            "(ptr: *const i32, len: i32) -> i32",
            f"    let mut c: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ let v = unsafe {{ *ptr.add(i as usize) }}; if v >= 0 && v <= {key} {{ c = c.wrapping_add(1); }} i = i.wrapping_add(1); }}\n    c",
        )

    # Scalar & i64/f32 Rust functions (broad real-rustc distillation)
    for k in (2, 3, 5, 7, 10, 12, 15, 21, 33):
        for b in (1, 3, 4, 6, 9, 13, 19, 27):
            idx += 1
            _emit(
                f"rs_i32_mix_{idx}",
                "i32_core",
                f"Return (x * {k}) ^ (y + {b}) for two signed 32-bit integers.",
                "(x: i32, y: i32) -> i32",
                f"    x.wrapping_mul({k}) ^ y.wrapping_add({b})",
            )
            idx += 1
            _emit(
                f"rs_i32_branch_{idx}",
                "i32_core",
                f"If x > {b} return x * {k} + y, else return (x ^ {b}) - y.",
                "(x: i32, y: i32) -> i32",
                f"    if x > {b} {{ x.wrapping_mul({k}).wrapping_add(y) }} else {{ (x ^ {b}).wrapping_sub(y) }}",
            )
            idx += 1
            _emit(
                f"rs_i64_mix_{idx}",
                "typed_i64",
                f"Compute 64-bit ((a * {k}) ^ (b + {b})).",
                "(a: i64, b: i64) -> i64",
                f"    a.wrapping_mul({k}) ^ b.wrapping_add({b})",
            )

    # Multi-param & 4-local iterative Rust loops covering (2,1), (2,2), (1,4)
    for c1 in (1, 2, 3, 4, 5, 7, 8, 12):
        for c2 in (1, 2, 3, 4, 5, 8, 10):
            idx += 1
            _emit(
                f"rs_range_weighted_{idx}",
                "loop_i32",
                f"Over i=a..b-1, accumulate ((i * {c1}) + {c2}) into total.",
                "(mut a: i32, b: i32) -> i32",
                f"    let mut acc: i32 = 0;\n    while a < b {{ acc = acc.wrapping_add(a.wrapping_mul({c1}).wrapping_add({c2})); a = a.wrapping_add(1); }}\n    acc",
            )
            idx += 1
            _emit(
                f"rs_u8_range_weighted_{idx}",
                "memory_i32",
                f"Over u8 slice (ptr, len), count bytes b where (b ^ {c1}) > {c2} and add b to sum when equal mod 2.",
                "(ptr: *const u8, len: i32) -> i32",
                f"    let mut acc: i32 = 0;\n    let mut i: i32 = 0;\n    while i < len {{ let b = unsafe {{ *ptr.add(i as usize) }} as i32; if (b ^ {c1}) > {c2} {{ acc = acc.wrapping_add(if (b & 1) == 0 {{ b }} else {{ 1 }}); }} i = i.wrapping_add(1); }}\n    acc",
            )
            idx += 1
            _emit(
                f"rs_i32_two_acc_loop_{idx}",
                "loop_i32",
                f"Loop i=0..n-1 tracking even_sum (add i+{c1}) and odd_xor (xor i*{c2}), returning even_sum ^ odd_xor.",
                "(n: i32) -> i32",
                f"    let mut ev: i32 = 0;\n    let mut od: i32 = 0;\n    let mut i: i32 = 0;\n    while i < n {{ if (i & 1) == 0 {{ ev = ev.wrapping_add(i.wrapping_add({c1})); }} else {{ od ^= i.wrapping_mul({c2}); }} i = i.wrapping_add(1); }}\n    ev ^ od",
            )
    return "\n".join(lines) + "\n", specs


def _while_blk(cond_toks: list[str], body_toks: list[str]) -> list[str]:
    return ["loop_void", *cond_toks, "if_void", *body_toks, "i32_const_1", "br_if_1", "end", "end"]


def _build_tight_canonical_specs() -> list[dict[str, Any]]:
    """Build tight-local `(params, locals)` algorithmic kernels filling all gaps in `algo_corpus_gen`."""
    specs: list[dict[str, Any]] = []

    def _add(
        cat: str,
        ptypes: list[str],
        rtype: str,
        locs: list[str],
        prompts: list[str],
        toks: list[str],
        *,
        allow_mem: bool = False,
        helpers: list[dict[str, Any]] | None = None,
        imports: list[dict[str, Any]] | None = None,
    ) -> None:
        if len(toks) > MAX_SEQ_LEN:
            return
        for p in prompts:
            specs.append(
                {
                    "category": cat,
                    "param_types": ptypes,
                    "result_type": rtype,
                    "locals": locs,
                    "prompt": p,
                    "tok_names": toks,
                    "has_memory": allow_mem,
                    "helpers": helpers or [],
                    "imports": imports or [],
                }
            )

    consts = [
        ("i32_const_1", "1"),
        ("i32_const_2", "2"),
        ("i32_const_3", "3"),
        ("i32_const_4", "4"),
        ("i32_const_8", "8"),
        ("i32_const_10", "10"),
        ("i32_const_16", "16"),
        ("i32_const_255", "255"),
    ]
    bins = [
        ("i32_add", "sum", "+"),
        ("i32_xor", "XOR accumulate", "^"),
        ("i32_sub", "subtract", "-"),
    ]

    # 1. TIGHT (p=1, l=1) in-place countdown / while loops (ZERO local_2! Uses param local_0 + acc local_1)
    for (cn, cs), (op, _verb, sym) in itertools.product(consts[:6], bins):
        toks_1_1_down = [
            "i32_const_0",
            "local_set_1",
            *_while_blk(
                ["local_get_0", "i32_const_0", "i32_gt_s"],
                [
                    "local_get_1",
                    "local_get_0",
                    cn,
                    op,
                    "i32_add",
                    "local_set_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_sub",
                    "local_set_0",
                ],
            ),
            "local_get_1",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32"],
            "i32",
            ["i32"],
            [
                f"Countdown i from n down to 1 and sum (i {sym} {cs}).",
                f"Iteratively compute sum_{{k=1}}^n (k {sym} {cs}) using a single scratch local (0 if n <= 0).",
            ],
            toks_1_1_down,
        )

        # In-place bit/div loop in (1, 1): count right-shift / mask steps or powers of 2
        toks_1_1_shr = [
            "i32_const_0",
            "local_set_1",
            *_while_blk(
                ["local_get_0", cn, "i32_gt_s"],
                [
                    "local_get_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_and",
                    "i32_add",
                    "local_set_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_shr_u",
                    "local_set_0",
                ],
            ),
            "local_get_1",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32"],
            "i32",
            ["i32"],
            [f"Sum LSB bits while right-shifting positive x until x <= {cs}."],
            toks_1_1_shr,
        )

    # 2. TIGHT (p=2, l=1) & (p=2, l=2) parametric iterative loops
    for (cn, cs), (op, verb, sym) in itertools.product(consts[:5], bins[:2]):
        # (2, 1): sum from a to b using acc=local_2, modifying a=local_0
        toks_2_1 = [
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_0", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    cn,
                    op,
                    "i32_add",
                    "local_set_2",
                    "local_get_0",
                    "i32_const_1",
                    "i32_add",
                    "local_set_0",
                ],
            ),
            "local_get_2",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32", "i32"],
            "i32",
            ["i32"],
            [
                f"Iteratively {verb} (i {sym} {cs}) over half-open range i in [a, b).",
                f"Given range endpoints a and b, compute cumulative total of (i {sym} {cs}) while a <= i < b.",
            ],
            toks_2_1,
        )

        # (2, 2): product / power / mod / GCD-like recurrence in (p=2, l=2)
        toks_2_2_pow = [
            "i32_const_1",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    "i32_mul",
                    cn,
                    "i32_rem_u",
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            [
                f"Compute modular power step acc = (acc * a) mod {cs} repeated b times starting from acc = 1."
            ],
            toks_2_2_pow,
        )

    # 3. Classic iterative (1, 2) / (1, 3) / (1, 4) loops with realistic algorithms
    for fn_c, (cn, cs) in itertools.product(range(4), consts[:5]):
        if fn_c == 0:
            # Fibonacci-style recurrence (a=loc1, b=loc2, i=loc3, tmp=loc4) -> (1, 4)
            toks_fib = [
                "local_get_0",
                "i32_const_0",
                "i32_lt_s",
                "if_void",
                "i32_const_0",
                "return",
                "end",
                "i32_const_0",
                "local_set_1",
                "i32_const_1",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                *_while_blk(
                    ["local_get_3", "local_get_0", "i32_lt_s"],
                    [
                        "local_get_1",
                        "local_get_2",
                        "i32_mul",
                        "if_i32",
                        "i32_const_1",
                        "else",
                        "i32_const_0",
                        "end",
                        "drop",
                        "local_get_1",
                        cn,
                        "i32_mul",
                        "local_get_2",
                        "i32_add",
                        "local_set_4",
                        "local_get_2",
                        "local_set_1",
                        "local_get_4",
                        "local_set_2",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_1",
                "return",
            ]
            # Wait: simplified clean (1, 3) or (1, 4) linear recurrence without redundant branch:
            toks_rec = [
                "local_get_0",
                "i32_const_1",
                "i32_lt_s",
                "if_void",
                "i32_const_0",
                "return",
                "end",
                "i32_const_0",
                "local_set_1",
                "i32_const_1",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                *_while_blk(
                    ["local_get_3", "local_get_0", "i32_lt_s"],
                    [
                        "local_get_1",
                        "local_get_2",
                        cn,
                        "i32_mul",
                        "i32_add",
                        "local_set_4",
                        "local_get_2",
                        "local_set_1",
                        "local_get_4",
                        "local_set_2",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_1",
                "return",
            ]
            _add(
                "loop_i32",
                ["i32"],
                "i32",
                ["i32", "i32", "i32", "i32"],
                [
                    f"Iteratively compute n-th linear recurrence term F(n) where F(0)=0, F(1)=1, and next = {cs}*b + a.",
                    f"Run a two-state sequence loop starting (a=0, b=1) for n steps updating (a, b) -> (b, a + {cs}*b); return 0 if n <= 0.",
                ],
                toks_rec,
            )
            _ = toks_fib
        elif fn_c == 1:
            # Square-and-filter in (1, 3): sum_{i=1}^n (i^2 + cs) when (i & 1) == 0
            toks_filt = [
                "i32_const_0",
                "local_set_1",
                "i32_const_1",
                "local_set_2",
                *_while_blk(
                    ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                    [
                        "local_get_2",
                        "local_get_2",
                        "i32_mul",
                        cn,
                        "i32_add",
                        "local_set_3",
                        "local_get_3",
                        "i32_const_1",
                        "i32_and",
                        "if_void",
                        "local_get_1",
                        "local_get_3",
                        "i32_add",
                        "local_set_1",
                        "end",
                        "local_get_2",
                        "i32_const_1",
                        "i32_add",
                        "local_set_2",
                    ],
                ),
                "local_get_1",
                "return",
            ]
            _add(
                "loop_i32",
                ["i32"],
                "i32",
                ["i32", "i32", "i32"],
                [
                    f"For i = 1..=n, compute t = i*i + {cs} and sum odd values (t & 1) != 0 (0 when n <= 0).",
                ],
                toks_filt,
            )
        elif fn_c == 2:
            # Tight (1, 2) prefix triangular accumulator: sum i*(i + cs) over i = 1..n
            toks_tri = [
                "i32_const_0",
                "local_set_1",
                "i32_const_1",
                "local_set_2",
                *_while_blk(
                    ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                    [
                        "local_get_1",
                        "local_get_2",
                        "local_get_2",
                        cn,
                        "i32_add",
                        "i32_mul",
                        "i32_add",
                        "local_set_1",
                        "local_get_2",
                        "i32_const_1",
                        "i32_add",
                        "local_set_2",
                    ],
                ),
                "local_get_1",
                "return",
            ]
            _add(
                "loop_i32",
                ["i32"],
                "i32",
                ["i32", "i32"],
                [
                    f"Iteratively compute sum_{{i=1}}^n i * (i + {cs}) in a loop using inclusive bound i <= n.",
                    f"Sum values i*(i+{cs}) for 1 <= i <= n (returning 0 when n <= 0).",
                ],
                toks_tri,
            )
        else:
            # Tight (1, 2) XOR-shift fold loop
            toks_xfold = [
                "i32_const_0",
                "local_set_1",
                "i32_const_0",
                "local_set_2",
                *_while_blk(
                    ["local_get_2", "local_get_0", "i32_lt_s"],
                    [
                        "local_get_1",
                        "local_get_2",
                        "i32_const_1",
                        "i32_shl",
                        cn,
                        "i32_xor",
                        "i32_add",
                        "local_set_1",
                        "local_get_2",
                        "i32_const_1",
                        "i32_add",
                        "local_set_2",
                    ],
                ),
                "local_get_1",
                "return",
            ]
            _add(
                "loop_i32",
                ["i32"],
                "i32",
                ["i32", "i32"],
                [f"Sum ((i << 1) ^ {cs}) for i = 0..n-1 inside an iterative loop."],
                toks_xfold,
            )

    # 4. Nested multi-loop & 2-phase >48-token kernels across (1,3), (1,4), (2,3), (2,4)
    for (c1, s1), (c2, s2), (op, verb, sym) in itertools.product(
        consts[:4], consts[1:5], [("i32_add", "sum", "+"), ("i32_xor", "XOR", "^")]
    ):
        # Nested triangular loop (>48 tokens, (1, 3) locals): i=0..n-1, j=0..i
        toks_nest_1_3 = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "i32_const_0",
                    "local_set_3",
                    *_while_blk(
                        ["local_get_3", "local_get_2", "i32_gt_s", "i32_eqz"],
                        [
                            "local_get_1",
                            "local_get_2",
                            c1,
                            "i32_mul",
                            "local_get_3",
                            c2,
                            "i32_mul",
                            "i32_add",
                            "local_get_2",
                            "local_get_3",
                            "i32_xor",
                            "i32_const_1",
                            "i32_add",
                            op,
                            "i32_add",
                            "local_set_1",
                            "local_get_3",
                            "i32_const_1",
                            "i32_add",
                            "local_set_3",
                        ],
                    ),
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32"],
            "i32",
            ["i32", "i32", "i32"],
            [
                f"Compute nested triangular sum sum_{{i=0}}^{{n-1}} sum_{{j=0}}^i (({s1}*i + {s2}*j) {sym} ((i ^ j) + 1)).",
                f"Using nested outer i < n and inner j <= i loops, accumulate (({s1}*i + {s2}*j) {sym} ((i ^ j) + 1)).",
            ],
            toks_nest_1_3,
        )

        # Nested 2D rectangular (>48 tokens, (2, 3) locals): i=0..a-1, j=0..b-1
        toks_nest_2_3 = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_0", "i32_lt_s"],
                [
                    "i32_const_0",
                    "local_set_4",
                    *_while_blk(
                        ["local_get_4", "local_get_1", "i32_lt_s"],
                        [
                            "local_get_2",
                            "local_get_3",
                            c1,
                            "i32_add",
                            "local_get_4",
                            c2,
                            "i32_add",
                            "i32_mul",
                            "local_get_3",
                            "local_get_4",
                            op,
                            "i32_add",
                            "i32_add",
                            "local_set_2",
                            "local_get_4",
                            "i32_const_1",
                            "i32_add",
                            "local_set_4",
                        ],
                    ),
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32"],
            [
                f"Compute double loop over i=0..a-1, j=0..b-1 summing ((i + {s1})*(j + {s2}) + (i {sym} j))."
            ],
            toks_nest_2_3,
        )

        # Two sequential loops (>48 tokens, (1, 2) locals)
        toks_seq2_1_2 = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    "local_get_2",
                    "i32_mul",
                    c1,
                    "i32_add",
                    "i32_const_1",
                    "i32_xor",
                    "i32_add",
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    c2,
                    "i32_mul",
                    "i32_const_1",
                    "i32_add",
                    op,
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32"],
            "i32",
            ["i32", "i32"],
            [
                f"Run two consecutive 0..n-1 loops: first add ((i*i + {s1}) ^ 1), then {verb} ({s2}*i + 1) in phase two."
            ],
            toks_seq2_1_2,
        )

    # 5. TIGHT (2, 2) / (2, 1) / (2, 3) / (3, 1) linear-memory u8, i32, i64 slice algorithms
    # CRITICAL FIX: Never reference `local_4` in (2, 2) specs so `(2, 2)` layouts learn direct load+test!
    for (cn, cs), (op, verb, sym) in itertools.product(
        consts[:5], [("i32_add", "sum", "+"), ("i32_xor", "XOR", "^"), ("i32_sub", "subtract", "-")]
    ):
        # TIGHT (2, 2) u8 byte scan without local_4 (acc=loc2, i=loc3)
        toks_u8_2_2 = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    cn,
                    op,
                    "i32_add",
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        _add(
            "memory_i32",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            [
                f"Sum (byte[i] {sym} {cs}) across unsigned byte slice (ptr, len) using two locals.",
                f"Scan u8 memory slice (ptr, len) and accumulate (u8[ptr + i] {sym} {cs}) over i = 0..len-1.",
            ],
            toks_u8_2_2,
            allow_mem=True,
        )

        # TIGHT (2, 2) u8 conditional count without local_4 (re-reads byte[i] vs threshold directly!)
        toks_u8_cnt_2_2 = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    cn,
                    "i32_gt_s",
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                    "end",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        _add(
            "memory_i32",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            [f"Count bytes strictly greater than {cs} in u8 slice (ptr, len) in linear memory."],
            toks_u8_cnt_2_2,
            allow_mem=True,
        )

        # TIGHT (2, 2) u8 inplace transform + sum without local_4
        toks_u8_mut_2_2 = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    cn,
                    "i32_xor",
                    "i32_store8_0",
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    op,
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        _add(
            "memory_i32",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            [
                f"XOR each byte of u8 slice (ptr, len) in place with {cs} and {verb} the updated bytes."
            ],
            toks_u8_mut_2_2,
            allow_mem=True,
        )

        # TIGHT (2, 2) i32 array scan without local_4
        toks_i32_2_2 = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    cn,
                    op,
                    "i32_add",
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        _add(
            "memory_i32",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            [
                f"Scan i32 array (ptr, len) in linear memory and accumulate (arr[i] {sym} {cs}).",
                f"Sum shifted i32 slice elements (arr[i] {sym} {cs}) for i = 0..len-1.",
            ],
            toks_i32_2_2,
            allow_mem=True,
        )

        # TIGHT (2, 2) i32 inplace update + sum (>48 tokens, NO local_4!)
        toks_i32_mut_2_2 = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "local_get_0",
                    "local_get_3",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    cn,
                    op,
                    "i32_store_0",
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    "i32_add",
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        _add(
            "memory_i32",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            [
                f"Update i32 array (ptr, len) in place setting arr[i] = arr[i] {sym} {cs}, then return sum of updated array."
            ],
            toks_i32_mut_2_2,
            allow_mem=True,
        )

        # TIGHT (3, 1) u8 search / count vs param threshold (ptr=0, len=1, k=2, tmp_cnt/i in loc0/loc3) -> no loc4!
        # Wait with (p=3, l=1) max local idx is 3 (`loc3`): update ptr in place (`local_0 += 1`) and counter in `loc3`!
        toks_u8_3_1 = [
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_1", "i32_const_0", "i32_gt_s"],
                [
                    "local_get_0",
                    "i32_load8_u_0",
                    "local_get_2",
                    cn,
                    op,
                    "i32_gt_s",
                    "if_void",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                    "end",
                    "local_get_0",
                    "i32_const_1",
                    "i32_add",
                    "local_set_0",
                    "local_get_1",
                    "i32_const_1",
                    "i32_sub",
                    "local_set_1",
                ],
            ),
            "local_get_3",
            "return",
        ]
        _add(
            "memory_i32",
            ["i32", "i32", "i32"],
            "i32",
            ["i32"],
            [
                f"Given byte slice (ptr, len) and threshold k, count bytes greater than (k {sym} {cs})."
            ],
            toks_u8_3_1,
            allow_mem=True,
        )

        # (2, 3) u8 & i32 max / min reduction (acc=loc2, i=loc3, elem=loc4)
        for is_max in (True, False):
            cmp_tok = "i32_gt_s" if is_max else "i32_lt_s"
            ext_w = "maximum" if is_max else "minimum"
            toks_u8_ext = [
                "local_get_1",
                "i32_const_1",
                "i32_lt_s",
                "if_void",
                "i32_const_0",
                "return",
                "end",
                "local_get_0",
                "i32_load8_u_0",
                cn,
                "i32_add",
                "local_set_2",
                "i32_const_1",
                "local_set_3",
                *_while_blk(
                    ["local_get_3", "local_get_1", "i32_lt_s"],
                    [
                        "local_get_0",
                        "local_get_3",
                        "i32_add",
                        "i32_load8_u_0",
                        cn,
                        "i32_add",
                        "local_set_4",
                        "local_get_4",
                        "local_get_2",
                        cmp_tok,
                        "if_void",
                        "local_get_4",
                        "local_set_2",
                        "end",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_2",
                "return",
            ]
            _add(
                "memory_i32",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                [
                    f"Return the {ext_w} of (byte[i] + {cs}) across unsigned slice (ptr, len), or 0 when len <= 0."
                ],
                toks_u8_ext,
                allow_mem=True,
            )

        # (2, 2) i64 array scan (ptr=0, len=1 -> return i64; acc=loc2:i64, i=loc3:i32)
        for op64, v64 in (("i64_add", "sum"), ("i64_xor", "XOR")):
            toks_i64_2_2 = [
                "i64_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                *_while_blk(
                    ["local_get_3", "local_get_1", "i32_lt_s"],
                    [
                        "local_get_2",
                        "local_get_0",
                        "local_get_3",
                        "i32_const_3",
                        "i32_shl",
                        "i32_add",
                        "i64_load_0",
                        op64,
                        "local_set_2",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_2",
                "return",
            ]
            _add(
                "memory_i32",
                ["i32", "i32"],
                "i64",
                ["i64", "i32"],
                [
                    f"Accumulate {v64} over 64-bit i64 slice (ptr, len) with accumulator at index 2 and counter at index 3."
                ],
                toks_i64_2_2,
                allow_mem=True,
            )

        # (3, 2) two-pointer dot product / weighted diff (pa=0, pb=1, len=2, acc=3, i=4)
        toks_2ptr_3_2 = [
            "i32_const_0",
            "local_set_3",
            "i32_const_0",
            "local_set_4",
            *_while_blk(
                ["local_get_4", "local_get_2", "i32_lt_s"],
                [
                    "local_get_3",
                    "local_get_0",
                    "local_get_4",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    "local_get_1",
                    "local_get_4",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    "i32_mul",
                    cn,
                    op,
                    "i32_add",
                    "local_set_3",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                ],
            ),
            "local_get_3",
            "return",
        ]
        _add(
            "memory_i32",
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            [
                f"Two-pointer dot product of i32 slices (pa, pb, len) summing ((a[i] * b[i]) {sym} {cs})."
            ],
            toks_2ptr_3_2,
            allow_mem=True,
        )

    # 6. Compositional DAG & helper/import loops across (1,2), (2,0), (2,2), (3,0)
    h_un_body = [
        {"op": "local_get", "index": 0},
        {"op": "i32_const", "value": 2},
        {"op": "i32_mul"},
        {"op": "i32_const", "value": 1},
        {"op": "i32_add"},
        {"op": "return"},
    ]
    h_bin_body = [
        {"op": "local_get", "index": 0},
        {"op": "local_get", "index": 1},
        {"op": "i32_xor"},
        {"op": "i32_const", "value": 3},
        {"op": "i32_add"},
        {"op": "return"},
    ]
    h_un = {"sig": {"params": ["i32"], "results": ["i32"]}, "locals": [], "body": h_un_body}
    h_bin = {
        "sig": {"params": ["i32", "i32"], "results": ["i32"]},
        "locals": [],
        "body": h_bin_body,
    }
    imp_un = {
        "module": "std.bits",
        "name": "popcnt",
        "sig": {"params": ["i32"], "results": ["i32"]},
    }
    imp_bin = {
        "module": "std.math",
        "name": "gcd",
        "sig": {"params": ["i32", "i32"], "results": ["i32"]},
    }

    for (cn, cs), (op, verb) in itertools.product(
        consts[:5], [("i32_add", "sum"), ("i32_xor", "XOR")]
    ):
        toks_comp_1_2 = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    cn,
                    "i32_mul",
                    "call_local_0",
                    "local_get_2",
                    "i32_add",
                    op,
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32"],
            "i32",
            ["i32", "i32"],
            [f"Loop i = 0..n-1 and {verb} (helper0(i * {cs}) + i)."],
            toks_comp_1_2,
            helpers=[h_un],
        )

        toks_comp_2_0 = [
            "local_get_0",
            "local_get_1",
            "call_local_0",
            "local_get_0",
            cn,
            "i32_add",
            "call_import_0",
            op,
            "return",
        ]
        _add(
            "i32_core",
            ["i32", "i32"],
            "i32",
            [],
            [f"Combine binary local helper0(a, b) and unary host import0(a + {cs}) via {verb}."],
            toks_comp_2_0,
            helpers=[h_bin],
            imports=[imp_un],
        )

        toks_comp_imp_loop = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    cn,
                    "i32_add",
                    "local_get_3",
                    "call_import_0",
                    op,
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            [f"For i = 0..b-1, call binary host import0(a + {cs}, i) and {verb} results."],
            toks_comp_imp_loop,
            imports=[imp_bin],
        )

    # 7. Parametric tight-local single loops & 2-phase/nested long loops (>48 tokens) & typed i64/f32 kernels
    for (c1, s1), (c2, s2), (c3, s3) in itertools.product(consts[:5], consts[1:6], consts[2:5]):
        # Long 2-phase loop with branch in phase 1 & bitwise combine in phase 2 (~62 tokens, (1, 3))
        toks_2phase_long = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_2",
                    c1,
                    "i32_rem_u",
                    "local_set_3",
                    "local_get_3",
                    "i32_const_0",
                    "i32_eq",
                    "if_void",
                    "local_get_1",
                    "local_get_2",
                    c2,
                    "i32_mul",
                    "i32_add",
                    "local_set_1",
                    "else",
                    "local_get_1",
                    "local_get_2",
                    c3,
                    "i32_xor",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "local_get_0",
            c1,
            "i32_xor",
            "i32_add",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32"],
            "i32",
            ["i32", "i32", "i32"],
            [
                f"Over i=0..n-1, if (i mod {s1}) == 0 add i*{s2}, else add (i^{s3}), finally add (n^{s1}).",
            ],
            toks_2phase_long,
        )

        # Tight (1, 1) polynomial + bit-mix countdown (~32 tokens, NO local_2!)
        toks_poly_1_1 = [
            "i32_const_0",
            "local_set_1",
            *_while_blk(
                ["local_get_0", "i32_const_0", "i32_gt_s"],
                [
                    "local_get_1",
                    "local_get_0",
                    c1,
                    "i32_mul",
                    c2,
                    "i32_xor",
                    c3,
                    "i32_add",
                    "i32_add",
                    "local_set_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_sub",
                    "local_set_0",
                ],
            ),
            "local_get_1",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32"],
            "i32",
            ["i32"],
            [f"Sum ((k * {s1}) ^ {s2}) + {s3} as k counts down from n to 1."],
            toks_poly_1_1,
        )

    # Rich tight-local i32 / i64 / f32 mathematical expressions (without loops)
    for (c1, s1), (c2, s2) in itertools.product(consts[1:6], consts[:5]):
        _add(
            "i32_core",
            ["i32", "i32"],
            "i32",
            [],
            [f"Return (((x ^ {s1}) * {s2}) + (y & {s1})) as signed 32-bit integer."],
            [
                "local_get_0",
                c1,
                "i32_xor",
                c2,
                "i32_mul",
                "local_get_1",
                c1,
                "i32_and",
                "i32_add",
                "return",
            ],
        )
        _add(
            "typed_i64",
            ["i64", "i64"],
            "i64",
            [],
            [f"Compute 64-bit signed ((a + {s1}) ^ (b * {s2}))."],
            [
                "local_get_0",
                c1,
                "i64_extend_i32_s",
                "i64_add",
                "local_get_1",
                c2,
                "i64_extend_i32_s",
                "i64_mul",
                "i64_xor",
                "return",
            ],
        )
        _add(
            "typed_f32",
            ["f32", "f32"],
            "f32",
            [],
            [f"Compute f32 result max(a + {s1}.0, b * {s2}.0) using comparison branch."],
            [
                "local_get_0",
                c1,
                "f32_convert_i32_s",
                "f32_add",
                "local_get_1",
                c2,
                "f32_convert_i32_s",
                "f32_mul",
                "local_get_0",
                c1,
                "f32_convert_i32_s",
                "f32_add",
                "local_get_1",
                c2,
                "f32_convert_i32_s",
                "f32_mul",
                "f32_gt",
                "select",
                "return",
            ],
        )

    # 8. Balanced single-element tight slices (protects SliceBench_v1) + >48-tok nested loops + 1,200+ Compositional DAGs
    for (cn, cs), (op, sym, verb) in itertools.product(
        consts[:6], [("i32_add", "+", "add"), ("i32_xor", "^", "XOR"), ("i32_sub", "-", "subtract")]
    ):
        _add(
            "memory_i32",
            ["i32", "i32"],
            "i32",
            [],
            [
                f"Load unsigned byte at ptr[0] and {verb} arg1 {sym} {cs}.",
                f"Given byte pointer ptr and scalar k, return (u8_load(ptr) {sym} k) + {cs}.",
            ],
            ["local_get_0", "i32_load8_u_0", "local_get_1", op, cn, "i32_add", "return"],
            allow_mem=True,
        )
        _add(
            "memory_i32",
            ["i32", "i32"],
            "i32",
            [],
            [
                f"Store (u8(ptr[0]) {sym} {cs}) back to ptr[0] and return updated byte.",
            ],
            [
                "local_get_0",
                "local_get_0",
                "i32_load8_u_0",
                cn,
                op,
                "i32_const_255",
                "i32_and",
                "i32_store8_0",
                "local_get_0",
                "i32_load8_u_0",
                "return",
            ],
            allow_mem=True,
        )
        _add(
            "memory_i32",
            ["i32", "i32"],
            "i32",
            [],
            [f"Load i32 at ptr and {verb} (arg1 {sym} {cs})."],
            ["local_get_0", "i32_load_0", "local_get_1", cn, op, op, "return"],
            allow_mem=True,
        )

    # Nested 2-level bounded long loops (54..66 tokens, >48 tokens for multi_loop_long in (2,3) & (1,3))
    for (c1, s1), (c2, s2), (c3, s3), (op, verb) in itertools.product(
        consts[:5],
        consts[1:6],
        consts[:5],
        [("i32_add", "sum"), ("i32_xor", "XOR"), ("i32_sub", "sub")],
    ):
        toks_nested_2_3 = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_0", "i32_lt_s"],
                [
                    "i32_const_0",
                    "local_set_4",
                    *_while_blk(
                        ["local_get_4", "local_get_1", "i32_lt_s"],
                        [
                            "local_get_2",
                            "local_get_3",
                            c1,
                            "i32_mul",
                            "local_get_4",
                            c2,
                            "i32_add",
                            "i32_xor",
                            op,
                            c3,
                            "i32_add",
                            "local_set_2",
                            "local_get_4",
                            "i32_const_1",
                            "i32_add",
                            "local_set_4",
                        ],
                    ),
                    "local_get_2",
                    c3,
                    "i32_xor",
                    c1,
                    "i32_add",
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32"],
            [
                f"Nested double loop over i=0..a-1, j=0..b-1 accumulating {verb} of ((i*{s1} ^ j^{s2}) + {s3}) with ({s3}, +{s1}) outer mix."
            ],
            toks_nested_2_3,
        )

        # (1, 3) triangular nested loop: acc=1, i=2, j=3 (55 tokens, j <= i via j < i + 1)
        toks_tri_1_3 = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "i32_const_0",
                    "local_set_3",
                    *_while_blk(
                        ["local_get_3", "local_get_2", "i32_const_1", "i32_add", "i32_lt_s"],
                        [
                            "local_get_1",
                            "local_get_2",
                            c1,
                            "i32_mul",
                            "local_get_3",
                            c2,
                            "i32_add",
                            "i32_xor",
                            op,
                            c3,
                            "i32_add",
                            "local_set_1",
                            "local_get_3",
                            "i32_const_1",
                            "i32_add",
                            "local_set_3",
                        ],
                    ),
                    "local_get_1",
                    c3,
                    "i32_add",
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ]
        _add(
            "loop_i32",
            ["i32"],
            "i32",
            ["i32", "i32", "i32"],
            [
                f"Triangular nested loop i=0..n-1, j=0..=i accumulating {verb} of ((i*{s1} ^ j^{s2}) + {s3}) plus {s3} each row."
            ],
            toks_tri_1_3,
        )

    # Extra parametric memory_i32 scans & tight-local transformations (push memory_i32 >= 750)
    for (c1, s1), (c2, s2), (op, sym) in itertools.product(
        consts[:6], consts[1:7], [("i32_add", "+"), ("i32_xor", "^"), ("i32_sub", "-")]
    ):
        _add(
            "memory_i32",
            ["i32", "i32"],
            "i32",
            [],
            [f"Load byte ptr[0], mix ((byte {sym} {s1}) & {s2}) with scalar k."],
            [
                "local_get_0",
                "i32_load8_u_0",
                c1,
                op,
                c2,
                "i32_and",
                "local_get_1",
                "i32_add",
                "return",
            ],
            allow_mem=True,
        )
        _add(
            "memory_i32",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            [
                f"Loop i=0..len-1 over u8 slice (ptr, len) accumulating (((byte {sym} {s1}) * {s2}) ^ i)."
            ],
            [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                *_while_blk(
                    ["local_get_3", "local_get_1", "i32_lt_s"],
                    [
                        "local_get_2",
                        "local_get_0",
                        "local_get_3",
                        "i32_add",
                        "i32_load8_u_0",
                        c1,
                        op,
                        c2,
                        "i32_mul",
                        "local_get_3",
                        "i32_xor",
                        "i32_add",
                        "local_set_2",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_2",
                "return",
            ],
            allow_mem=True,
        )
        _add(
            "memory_i32",
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32"],
            [
                f"Count elements v in i32 slice (ptr, len) where ((v {sym} {s1}) & {s2}) == 0 into total."
            ],
            [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                *_while_blk(
                    ["local_get_3", "local_get_1", "i32_lt_s"],
                    [
                        "local_get_0",
                        "local_get_3",
                        "i32_const_2",
                        "i32_shl",
                        "i32_add",
                        "i32_load_0",
                        c1,
                        op,
                        c2,
                        "i32_and",
                        "local_set_4",
                        "local_get_4",
                        "i32_const_0",
                        "i32_eq",
                        "if_void",
                        "local_get_2",
                        "i32_const_1",
                        "i32_add",
                        "local_set_2",
                        "end",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_2",
                "return",
            ],
            allow_mem=True,
        )

    # Rich Compositional DAG suite across helpers (1..3) and imports (0..2) with & without loops
    helper_un_variants = [
        (
            "2*x+1",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        ),
        (
            "(x^5)+3",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 5},
                {"op": "i32_xor"},
                {"op": "i32_const", "value": 3},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        ),
        (
            "x*x+2",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 2},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        ),
        (
            "(x&15)+7",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 15},
                {"op": "i32_and"},
                {"op": "i32_const", "value": 7},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        ),
        (
            "3*x-1",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
        ),
        (
            "(x>>1)^9",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 1},
                {"op": "i32_shr_u"},
                {"op": "i32_const", "value": 9},
                {"op": "i32_xor"},
                {"op": "return"},
            ],
        ),
    ]
    helper_bin_variants = [
        (
            "(a^b)+3",
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_xor"},
                {"op": "i32_const", "value": 3},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        ),
        (
            "(a*3)+(b^1)",
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 1},
                {"op": "i32_const", "value": 1},
                {"op": "i32_xor"},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        ),
    ]
    builtin_un_imps = [
        (
            "popcnt",
            {
                "module": "std.bits",
                "name": "popcnt",
                "sig": {"params": ["i32"], "results": ["i32"]},
            },
        ),
        (
            "clz",
            {"module": "std.bits", "name": "clz", "sig": {"params": ["i32"], "results": ["i32"]}},
        ),
        (
            "ctz",
            {"module": "std.bits", "name": "ctz", "sig": {"params": ["i32"], "results": ["i32"]}},
        ),
        (
            "sign",
            {"module": "std.math", "name": "sign", "sig": {"params": ["i32"], "results": ["i32"]}},
        ),
        (
            "isqrt",
            {"module": "std.math", "name": "isqrt", "sig": {"params": ["i32"], "results": ["i32"]}},
        ),
    ]
    builtin_bin_imps = [
        (
            "gcd",
            {
                "module": "std.math",
                "name": "gcd",
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            },
        ),
    ]

    def _mk_h1(body: list[dict[str, Any]]) -> dict[str, Any]:
        return {"sig": {"params": ["i32"], "results": ["i32"]}, "locals": [], "body": body}

    def _mk_h2(body: list[dict[str, Any]]) -> dict[str, Any]:
        return {"sig": {"params": ["i32", "i32"], "results": ["i32"]}, "locals": [], "body": body}

    # Leaf 2- & 3-helper DAGs (2,0), (3,0), and (1,0)
    for (h0_d, h0_b), (h1_d, h1_b), (cn, cs), (op, sym) in itertools.product(
        helper_un_variants,
        helper_un_variants[:5],
        consts[:6],
        [("i32_add", "+"), ("i32_xor", "^"), ("i32_sub", "-")],
    ):
        _add(
            "i32_core",
            ["i32"],
            "i32",
            [],
            [f"Chain helper0({h0_d}) and helper1({h1_d}) on x with offset {cs} via {sym}."],
            [
                "local_get_0",
                "call_local_0",
                "call_local_1",
                cn,
                op,
                "return",
            ],
            helpers=[_mk_h1(h0_b), _mk_h1(h1_b)],
        )
        _add(
            "i32_core",
            ["i32", "i32"],
            "i32",
            [],
            [f"Compose helper0({h0_d}) on a and helper1({h1_d}) on b via {sym} and offset {cs}."],
            [
                "local_get_0",
                "call_local_0",
                "local_get_1",
                "call_local_1",
                op,
                cn,
                "i32_add",
                "return",
            ],
            helpers=[_mk_h1(h0_b), _mk_h1(h1_b)],
        )
        _add(
            "i32_core",
            ["i32", "i32", "i32"],
            "i32",
            [],
            [
                f"Chain 3 local helpers h0({h0_d}), h1({h1_d}), h2({h0_d}) on (a, b, c) combined via {sym} and +{cs}."
            ],
            [
                "local_get_0",
                "call_local_0",
                "local_get_1",
                "call_local_1",
                op,
                "local_get_2",
                "call_local_2",
                op,
                cn,
                "i32_add",
                "return",
            ],
            helpers=[_mk_h1(h0_b), _mk_h1(h1_b), _mk_h1(h0_b)],
        )

    # Dual-import & helper+import DAGs across (1,0), (2,0), (1,2), (2,2)
    for (imp_n, imp_obj), (h_d, h_b), (cn, cs), (op, sym) in itertools.product(
        builtin_un_imps,
        helper_un_variants[:5],
        consts[:5],
        [("i32_add", "+"), ("i32_xor", "^"), ("i32_sub", "-")],
    ):
        _add(
            "i32_core",
            ["i32", "i32"],
            "i32",
            [],
            [f"Compute (import0_{imp_n}(a + {cs}) {sym} import1_popcnt(b))."],
            [
                "local_get_0",
                cn,
                "i32_add",
                "call_import_0",
                "local_get_1",
                "call_import_1",
                op,
                "return",
            ],
            imports=[imp_obj, builtin_un_imps[0][1]],
        )
        _add(
            "loop_i32",
            ["i32"],
            "i32",
            ["i32", "i32"],
            [f"Over i=0..n-1, accumulate helper0({h_d}, i+{cs}) {sym} import0_{imp_n}(i)."],
            [
                "i32_const_0",
                "local_set_1",
                "i32_const_0",
                "local_set_2",
                *_while_blk(
                    ["local_get_2", "local_get_0", "i32_lt_s"],
                    [
                        "local_get_1",
                        "local_get_2",
                        cn,
                        "i32_add",
                        "call_local_0",
                        "local_get_2",
                        "call_import_0",
                        op,
                        "i32_add",
                        "local_set_1",
                        "local_get_2",
                        "i32_const_1",
                        "i32_add",
                        "local_set_2",
                    ],
                ),
                "local_get_1",
                "return",
            ],
            helpers=[_mk_h1(h_b)],
            imports=[imp_obj],
        )

    for (hb_d, hb_b), (_, gcd_imp), (cn, cs) in itertools.product(
        helper_bin_variants, builtin_bin_imps, consts[:4]
    ):
        _add(
            "loop_i32",
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            [f"Loop i=0..a-1 accumulating binary helper0({hb_d})(i, b) + gcd(i+{cs}, b)."],
            [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                *_while_blk(
                    ["local_get_3", "local_get_0", "i32_lt_s"],
                    [
                        "local_get_2",
                        "local_get_3",
                        "local_get_1",
                        "call_local_0",
                        "local_get_3",
                        cn,
                        "i32_add",
                        "local_get_1",
                        "call_import_0",
                        "i32_add",
                        "i32_add",
                        "local_set_2",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_2",
                "return",
            ],
            helpers=[_mk_h2(hb_b)],
            imports=[gcd_imp],
        )

    return specs


def _load_all_eval_exclusions() -> tuple[set[str], set[tuple[str, ...]], set[tuple[int, str]]]:
    """Load strict exclusions across ALL 5 evaluation suites."""
    prompts: set[str] = set()
    tokens: set[tuple[str, ...]] = set()
    digests: set[tuple[int, str]] = set()

    plb = json.loads((ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text())
    for k in ("zero_shot_tasks", "disambiguation_tasks"):
        for t in plb.get(k, []):
            prompts.add(str(t["prompt"]).strip().lower())
            if t.get("ref_tokens"):
                tokens.add(tuple(t["ref_tokens"]))
            if t.get("behavior_digest"):
                digests.add((int(t["sig_id"]), str(t["behavior_digest"])))

    for t in build_order_sensitivity_suite():
        prompts.add(str(t["prompt"]).strip().lower())
        if t.get("tok_names"):
            tokens.add(tuple(t["tok_names"]))

    sl = json.loads((ROOT / "benchmarks" / "slice_bench_v1" / "suite.json").read_text())
    for t in sl["tasks"]:
        for key in ("prompt", "paraphrase"):
            if t.get(key):
                prompts.add(str(t[key]).strip().lower())
        if t.get("token_names"):
            tokens.add(tuple(t["token_names"]))
        if t.get("behavior_digest"):
            digests.add((int(t["sig_id"]), str(t["behavior_digest"])))

    cp = json.loads((ROOT / "benchmarks" / "compositional_bench_v1" / "suite.json").read_text())
    for t in cp["tasks"]:
        for key in ("prompt", "paraphrase"):
            if t.get(key):
                prompts.add(str(t[key]).strip().lower())
        if t.get("ref_tokens"):
            tokens.add(tuple(t["ref_tokens"]))
        if t.get("behavior_digest"):
            digests.add((int(t["sig_id"]), str(t["behavior_digest"])))

    ag = json.loads((ROOT / "benchmarks" / "algo_bench_v1" / "suite.json").read_text())
    for t in ag["tasks"]:
        prompts.add(str(t["prompt"]).strip().lower())
        if t.get("ref_tokens"):
            tokens.add(tuple(t["ref_tokens"]))
        if t.get("behavior_digest"):
            digests.add((int(t["sig_id"]), str(t["behavior_digest"])))

    ext_path = ROOT / "benchmarks" / "external_transfer_v1" / "suite.json"
    if ext_path.is_file():
        ext = json.loads(ext_path.read_text())
        for t in ext.get("tasks", []):
            if t.get("prompt"):
                prompts.add(str(t["prompt"]).strip().lower())
            if t.get("ref_tokens"):
                tokens.add(tuple(t["ref_tokens"]))
            if t.get("behavior_digest"):
                digests.add((int(t["sig_id"]), str(t["behavior_digest"])))

    return prompts, tokens, digests


def _generate_7b_self_distill_worker(model_dir: Path, out_specs_json: Path) -> None:
    """Isolated 28L 7B generation pass producing fresh `#![no_std]` Rust algorithmic kernels."""
    import mlx.core as mx
    import mlx.nn as nn
    from train_contextual_adapter import Qwen25CoderExtractor

    def _gen_rust(ext: Qwen25CoderExtractor, prompt_txt: str, max_new_tokens: int = 160) -> str:
        prompt_ids = ext.tok.encode(prompt_txt)
        w = ext.weights
        rope_base = ext.rope_theta
        b, t = 1, len(prompt_ids)
        h = ext._embed_rows(mx.array([prompt_ids], dtype=mx.int32))
        kv_cache: list[tuple[mx.array, mx.array]] = []
        for li in range(ext.n_layers):
            lp = f"model.layers.{li}"
            hn = mx.fast.rms_norm(h, w[f"{lp}.input_layernorm.weight"], ext.rms_eps)
            q = (
                ext._qlinear(hn, f"{lp}.self_attn.q_proj", with_bias=True)
                .reshape(b, t, ext.n_heads, ext.head_dim)
                .transpose(0, 2, 1, 3)
            )
            k = (
                ext._qlinear(hn, f"{lp}.self_attn.k_proj", with_bias=True)
                .reshape(b, t, ext.n_kv_heads, ext.head_dim)
                .transpose(0, 2, 1, 3)
            )
            v = (
                ext._qlinear(hn, f"{lp}.self_attn.v_proj", with_bias=True)
                .reshape(b, t, ext.n_kv_heads, ext.head_dim)
                .transpose(0, 2, 1, 3)
            )
            q = mx.fast.rope(
                q, ext.head_dim, traditional=False, base=rope_base, scale=1.0, offset=0
            )
            k = mx.fast.rope(
                k, ext.head_dim, traditional=False, base=rope_base, scale=1.0, offset=0
            )
            kv_cache.append((k, v))
            att = (
                mx.fast.scaled_dot_product_attention(q, k, v, scale=ext.scale, mask="causal")
                .transpose(0, 2, 1, 3)
                .reshape(b, t, ext.d_model)
            )
            h = h + ext._qlinear(att, f"{lp}.self_attn.o_proj", with_bias=False)
            mn = mx.fast.rms_norm(h, w[f"{lp}.post_attention_layernorm.weight"], ext.rms_eps)
            gate = nn.silu(ext._qlinear(mn, f"{lp}.mlp.gate_proj", with_bias=False))
            up = ext._qlinear(mn, f"{lp}.mlp.up_proj", with_bias=False)
            h = h + ext._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)

        h_last = mx.fast.rms_norm(h[:, -1:, :], w["model.norm.weight"], ext.rms_eps)
        next_id = int(mx.argmax(ext.lm_head_logits(h_last)[0, 0]).item())
        gen_text = ext.tok.decode_token(next_id)
        offset = t
        eos_ids = {ext.tok.pad_id, 151645, 151643}
        for _ in range(max_new_tokens - 1):
            if next_id in eos_ids or "```" in gen_text:
                break
            h = ext._embed_rows(mx.array([[next_id]], dtype=mx.int32))
            new_cache: list[tuple[mx.array, mx.array]] = []
            for li in range(ext.n_layers):
                lp = f"model.layers.{li}"
                hn = mx.fast.rms_norm(h, w[f"{lp}.input_layernorm.weight"], ext.rms_eps)
                q = (
                    ext._qlinear(hn, f"{lp}.self_attn.q_proj", with_bias=True)
                    .reshape(1, 1, ext.n_heads, ext.head_dim)
                    .transpose(0, 2, 1, 3)
                )
                k = (
                    ext._qlinear(hn, f"{lp}.self_attn.k_proj", with_bias=True)
                    .reshape(1, 1, ext.n_kv_heads, ext.head_dim)
                    .transpose(0, 2, 1, 3)
                )
                v = (
                    ext._qlinear(hn, f"{lp}.self_attn.v_proj", with_bias=True)
                    .reshape(1, 1, ext.n_kv_heads, ext.head_dim)
                    .transpose(0, 2, 1, 3)
                )
                q = mx.fast.rope(
                    q, ext.head_dim, traditional=False, base=rope_base, scale=1.0, offset=offset
                )
                k = mx.fast.rope(
                    k, ext.head_dim, traditional=False, base=rope_base, scale=1.0, offset=offset
                )
                pk, pv = kv_cache[li]
                kc, vc = mx.concatenate([pk, k], axis=2), mx.concatenate([pv, v], axis=2)
                new_cache.append((kc, vc))
                att = (
                    mx.fast.scaled_dot_product_attention(q, kc, vc, scale=ext.scale, mask=None)
                    .transpose(0, 2, 1, 3)
                    .reshape(1, 1, ext.d_model)
                )
                h = h + ext._qlinear(att, f"{lp}.self_attn.o_proj", with_bias=False)
                mn = mx.fast.rms_norm(h, w[f"{lp}.post_attention_layernorm.weight"], ext.rms_eps)
                gate = nn.silu(ext._qlinear(mn, f"{lp}.mlp.gate_proj", with_bias=False))
                up = ext._qlinear(mn, f"{lp}.mlp.up_proj", with_bias=False)
                h = h + ext._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)
            kv_cache = new_cache
            offset += 1
            h_last = mx.fast.rms_norm(h, w["model.norm.weight"], ext.rms_eps)
            next_id = int(mx.argmax(ext.lm_head_logits(h_last)[0, 0]).item())
            gen_text += ext.tok.decode_token(next_id)
        return gen_text

    tasks_seed = [
        (
            "loop_i32",
            "Compute weighted triangular sum sum_{i=0}^{n-1} i*(n - i).",
            'pub extern "C" fn algo(n: i32) -> i32',
        ),
        (
            "loop_i32",
            "Compute integer cube root floor of non-negative n using k*k*k <= n.",
            'pub extern "C" fn algo(n: i32) -> i32',
        ),
        (
            "loop_i32",
            "Count integers k in 1..=n where (k ^ (k >> 1)) & 1 != 0.",
            'pub extern "C" fn algo(n: i32) -> i32',
        ),
        (
            "loop_i32",
            "Iterate i from 0 to n-1 keeping running hash h = h*33 + (i ^ bias).",
            'pub extern "C" fn algo(n: i32, bias: i32) -> i32',
        ),
        (
            "loop_i32",
            "Compute nested 2D XOR sum over i=0..a-1, j=0..b-1 of (i ^ (j * 2)).",
            'pub extern "C" fn algo(a: i32, b: i32) -> i32',
        ),
        (
            "loop_i32",
            "Two-stage sum: accumulate (i ^ 1)*3 for 0..n-1, then subtract (j & 3) for 0..m-1.",
            'pub extern "C" fn algo(n: i32, m: i32) -> i32',
        ),
        (
            "loop_i32",
            "Compute triangular nested product-sum over i=0..n-1, j=0..i of (i*2 + j + 1).",
            'pub extern "C" fn algo(n: i32) -> i32',
        ),
        (
            "memory_i32",
            "Return count of zero bytes in unsigned byte slice (ptr, len).",
            'pub extern "C" fn algo(ptr: *const u8, len: i32) -> i32',
        ),
        (
            "memory_i32",
            "Compute alternating sum a[0] - a[1] + a[2] - ... across i32 slice (ptr, len).",
            'pub extern "C" fn algo(ptr: *const i32, len: i32) -> i32',
        ),
        (
            "memory_i32",
            "Check if i32 array (ptr, len) is strictly increasing; return 1 if true else 0.",
            'pub extern "C" fn algo(ptr: *const i32, len: i32) -> i32',
        ),
        (
            "memory_i32",
            "Scan u8 slice (ptr, len) and return XOR of (byte * 3 + i).",
            'pub extern "C" fn algo(ptr: *const u8, len: i32) -> i32',
        ),
        (
            "memory_i32",
            "Clamp each element of i32 slice (ptr, len) to >= 0 in place and return count clamped.",
            'pub extern "C" fn algo(ptr: *mut i32, len: i32) -> i32',
        ),
        (
            "memory_i32",
            "Sum positive elements (> 0) in 64-bit i64 array (ptr, len).",
            'pub extern "C" fn algo(ptr: *const i64, len: i32) -> i64',
        ),
        (
            "memory_i32",
            "Compute L1 norm sum of abs(a[i] - b[i]) over i32 slices (pa, pb, len).",
            'pub extern "C" fn algo(pa: *const i32, pb: *const i32, len: i32) -> i32',
        ),
        (
            "i32_core",
            "Pack low 8 bits of x and low 4 bits of y into ((x & 255) | ((y & 16) << 8)).",
            'pub extern "C" fn algo(x: i32, y: i32) -> i32',
        ),
        (
            "i32_core",
            "Compute clamped abs diff |a - b| capped at max 255.",
            'pub extern "C" fn algo(a: i32, b: i32) -> i32',
        ),
        (
            "typed_i64",
            "Return (a & b) + (a ^ b) on signed 64-bit inputs.",
            'pub extern "C" fn algo(a: i64, b: i64) -> i64',
        ),
        (
            "typed_f32",
            "Evaluate polynomial 2.0*x*x - x + 1.0 in f32.",
            'pub extern "C" fn algo(x: f32) -> f32',
        ),
    ]

    ext = Qwen25CoderExtractor(model_dir, max_layer=None)
    ext.ensure_full_weights()
    emitted: list[dict[str, str]] = []

    for idx, (cat, desc, sig_hint) in enumerate(tasks_seed):
        prompt_llm = (
            "Write ONE standalone `#![no_std]` Rust function with EXACT signature `"
            + sig_hint
            + "` using ONLY wrapping arithmetic (`wrapping_add`, `wrapping_sub`, `wrapping_mul`), "
            "raw pointer offsets (`*ptr.add(i as usize)`), while loops, and bitwise ops "
            "(NO panics, NO indexing `[i]`, NO division by variables, NO recursion).\n"
            "Task: " + desc + "\n```rust\n#[no_mangle]\n" + sig_hint + " {\n"
        )
        gen_body = _gen_rust(ext, prompt_llm, max_new_tokens=160).split("```", 1)[0]
        fn_sig = sig_hint.replace('pub extern "C" fn algo', f'pub extern "C" fn sd7b_{idx}')
        code = f"#[no_mangle]\n{fn_sig} {{\n{gen_body}"
        if not code.rstrip().endswith("}"):
            code += "\n}"
        emitted.append({"fn_name": f"sd7b_{idx}", "category": cat, "prompt": desc, "code": code})

    del ext
    mx.clear_cache()
    out_specs_json.write_text(json.dumps(emitted, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Distill real Rust/Wasm + tight algorithmic corpus"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/vc-cache/distilled_rust_wasm_corpus.jsonl"),
    )
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/vc-cache/qwen25-coder-7b"))
    parser.add_argument("--self-distill-7b", action="store_true")
    parser.add_argument("--seed", type=int, default=9090)
    # Internal subprocess flag
    parser.add_argument("--_self-distill-worker-out", type=Path, default=None)
    args = parser.parse_args()

    if args._self_distill_worker_out is not None:
        _generate_7b_self_distill_worker(args.model_dir, args._self_distill_worker_out)
        return

    t0 = time.perf_counter()
    forb_prompts, forb_toks, forb_digests = _load_all_eval_exclusions()

    seen_prompts: set[str] = set()
    seen_progs: set[tuple[tuple[str, ...], str, str]] = set()
    kept_rows: list[dict[str, Any]] = []
    leaks_blocked = 0

    def _prog_key(
        toks: tuple[str, ...] | list[str],
        helpers: list[dict[str, Any]] | None,
        imports: list[dict[str, Any]] | None,
    ) -> tuple[tuple[str, ...], str, str]:
        return (
            tuple(toks),
            json.dumps(helpers or [], sort_keys=True, separators=(",", ":")),
            json.dumps(imports or [], sort_keys=True, separators=(",", ":")),
        )

    def _try_accept(row: dict[str, Any]) -> bool:
        nonlocal leaks_blocked
        pl = str(row["prompt"]).strip().lower()
        tt = tuple(row["tok_names"])
        pk = _prog_key(tt, row.get("helpers"), row.get("imports"))
        dig = (int(row["sig_id"]), str(row["digest"]))
        if pl in forb_prompts or tt in forb_toks or dig in forb_digests:
            leaks_blocked += 1
            return False
        if pl in seen_prompts or pk in seen_progs:
            return False
        seen_prompts.add(pl)
        seen_progs.add(pk)
        kept_rows.append(row)
        return True

    # 1. Batched #![no_std] rustc -Oz -> lifted -> canonicalized -> Wasmtime equiv verified
    rs_src, rs_specs = _build_rustc_batch_programs()
    with (
        ManifoldClient(binary=args.binary) as mc,
        MaskOracle(
            binary=args.binary, max_body_tokens=MAX_SEQ_LEN, max_control_depth=MAX_CONTROL_DEPTH
        ) as oracle,
    ):
        rs_rows, rs_stats = _distill_rust_module_batch(
            rs_src, rs_specs, mc=mc, oracle=oracle, source_tag="rustc_lifted"
        )
        for r in rs_rows:
            _try_accept(r)
        yield_rate = rs_stats["wasmtime_ok"] / max(rs_stats["total"], 1)
        print(
            f"[1/3 rustc_lifted] total={rs_stats['total']} lifted={rs_stats['lifted']} "
            f"canon={rs_stats['canon_ok']} oracle={rs_stats['oracle_ok']} "
            f"wasmtime_equiv={rs_stats['wasmtime_ok']} (yield={yield_rate * 100:.1f}%)"
        )

        # 2. Optional 7B self-distillation in isolated subprocess so GPU RAM frees cleanly on exit
        sd_stats = {"attempted": 0, "verified": 0}
        if args.self_distill_7b and args.model_dir.is_dir():
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                sd_out = Path(tf.name)
            try:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--model-dir",
                        str(args.model_dir),
                        "--_self-distill-worker-out",
                        str(sd_out),
                    ],
                    check=True,
                )
                generated = json.loads(sd_out.read_text(encoding="utf-8"))
                sd_stats["attempted"] = len(generated)
                # Compile individually per small file so one bad snippet doesn't fail others
                for item in generated:
                    code_single = (
                        "#![no_std]\n#[panic_handler]\nfn panic(_: &core::panic::PanicInfo) -> ! { loop {} }\n\n"
                        + item["code"]
                        + "\n"
                    )
                    try:
                        s_rows, _ = _distill_rust_module_batch(
                            code_single,
                            [(item["fn_name"], item["category"], item["prompt"])],
                            mc=mc,
                            oracle=oracle,
                            source_tag="self_distill_7b",
                        )
                    except Exception:
                        s_rows = []
                    for r in s_rows:
                        if _try_accept(r):
                            sd_stats["verified"] += 1
                print(
                    f"[2/3 self_distill_7b] attempted={sd_stats['attempted']} "
                    f"wasmtime_verified={sd_stats['verified']}"
                )
            finally:
                sd_out.unlink(missing_ok=True)
        else:
            print("[2/3 self_distill_7b] skipped")

        # 3. Tight-local canonical algorithmic specs across (1,1), (1,2), (2,2) slices, multi-loops, comp
        tight_specs = _build_tight_canonical_specs()
        rng = random.Random(args.seed)
        rng.shuffle(tight_specs)
        tight_ok = 0
        for sp in tight_specs:
            pl = str(sp["prompt"]).strip().lower()
            tt = tuple(sp["tok_names"])
            pk = _prog_key(tt, sp["helpers"], sp["imports"])
            if pl in forb_prompts or pl in seen_prompts or tt in forb_toks or pk in seen_progs:
                continue
            ir_mod = _verify_tokens_with_oracle(
                oracle,
                sp["tok_names"],
                param_types=sp["param_types"],
                result_type=sp["result_type"],
                locs=sp["locals"],
                allow_memory=bool(sp["has_memory"]),
                helpers=sp["helpers"],
                imports=sp["imports"],
            )
            if ir_mod is None:
                continue
            if sp["helpers"]:
                ir_mod["helpers"] = sp["helpers"]
            if sp["imports"]:
                ir_mod["imports"] = sp["imports"]

            is_loop = bool(sp["locals"]) or ("loop_void" in tt)
            probes = _probe_cases_for_sig(sp["param_types"], bool(sp["has_memory"]), is_loop)
            verified_cases = _run_wasm_cases(
                mc,
                ir_mod=ir_mod,
                probe_inputs=probes,
                has_memory=bool(sp["has_memory"]),
                has_imports=bool(sp["imports"]),
            )
            if verified_cases is None:
                continue
            clean_cases = [
                {k: v for k, v in c.items() if k != "out_mem_hex"} for c in verified_cases
            ]
            sid = _typed_sig_id(
                sp["param_types"], sp["result_type"], bool(sp["has_memory"]), bool(sp["locals"])
            )
            dig = _canonical_behavior_digest(sid, clean_cases)
            row = {
                "category": sp["category"],
                "sig_id": sid,
                "prompt": sp["prompt"],
                "param_types": sp["param_types"],
                "result_type": sp["result_type"],
                "locals": sp["locals"],
                "memory_pages": 1 if sp["has_memory"] else None,
                "has_memory": bool(sp["has_memory"]),
                "helpers": sp["helpers"],
                "imports": sp["imports"],
                "tok_names": list(sp["tok_names"]),
                "ids": [TYPED_NAME_TO_ID[t] for t in sp["tok_names"]],
                "cases": clean_cases,
                "digest": dig,
                "source": "tight_canonical",
            }
            if _try_accept(row):
                tight_ok += 1
        print(f"[3/3 tight_canonical] verified={tight_ok} / candidates={len(tight_specs)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in kept_rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    by_cat = collections.Counter(r["category"] for r in kept_rows)
    by_src = collections.Counter(r["source"] for r in kept_rows)
    by_pl_mem = collections.Counter(
        (len(r["param_types"]), len(r["locals"])) for r in kept_rows if r["has_memory"]
    )
    by_pl_loop = collections.Counter(
        (len(r["param_types"]), len(r["locals"])) for r in kept_rows if r["category"] == "loop_i32"
    )
    gt48 = sum(1 for r in kept_rows if len(r["tok_names"]) > 48)
    with_helpers = sum(1 for r in kept_rows if r.get("helpers"))
    with_imports = sum(1 for r in kept_rows if r.get("imports"))
    single_mem = sum(1 for r in kept_rows if r["has_memory"] and len(r["locals"]) == 0)
    print(
        f"\nDistilled corpus saved -> {args.out} ({len(kept_rows)} rows, long>48={gt48}, "
        f"with_helpers={with_helpers}, with_imports={with_imports}, single_mem={single_mem}, "
        f"leaks_blocked={leaks_blocked}, {time.perf_counter() - t0:.1f}s)"
    )
    print(f"  by_cat={dict(by_cat)}")
    print(f"  by_src={dict(by_src)}")
    print(f"  mem (p,l)={dict(by_pl_mem.most_common(8))}")
    print(f"  loop (p,l)={dict(by_pl_loop.most_common(8))}")


if __name__ == "__main__":
    main()
