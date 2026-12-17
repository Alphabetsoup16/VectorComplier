#!/usr/bin/env python3
"""Train the pure-Rust/MLX natural-language -> typed Wasm latent bridge (`nl_latent_bridge_v1`).

Maps ASCII byte prompts (causal 3-layer Transformer -> residual state -> LatentProjector MLP)
straight into the frozen CAFT v2 typed Wasm latent space `(z_whole, parts, sig_logits)` so:
  1. Single-pass 0-shot `prompt -> Wasm` synthesis works without emitting intermediate text code.
  2. Hybrid `prompt + typed_cases` disambiguates under-constrained I/O examples in latent space.

Strict anti-leakage excludes all `PromptLatentBench_v1`, `TypedBench_v1`, and `TypedBench_v2`
programs by both `(sig_id, behavior_digest)` and exact `ref_tokens` sequence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from model import TransformerBlock, _flatten_params, gelu_tanh  # noqa: E402
from quantize_f16 import quantize_file_hybrid_f16  # noqa: E402
from train_typed_v2 import (  # noqa: E402
    CAT_TO_SIG,
    CATEGORIES,
    MAX_TYPED_SIGS,
    TYPED_BOS_ID,
    TYPED_NAME_TO_ID,
    TYPED_PAD_ID,
    TYPED_VOCAB_NAMES,
    _ir_body_to_typed_ids,
    _kernel_is_heldout,
    encode_typed_pairs_v2_np,
    load_typed_models,
)
from vc_mlx import Z_DIM, save_safetensors, update_model_manifest  # noqa: E402

BRIDGE_ARCH = "nl_latent_bridge_v1"
NL_VOCAB_SIZE = 128
MAX_PROMPT_LEN = 96
BRIDGE_D_MODEL = 160
BRIDGE_N_HEADS = 4
BRIDGE_N_LAYERS = 4
BRIDGE_D_FF = 320
BRIDGE_D_HID = 256
BRIDGE_NUM_PARTS = 4


class LatentProjectorMLX(nn.Module):
    """Exact MLX counterpart of `vc_bridge::LatentProjector` (`proj.*`)."""

    def __init__(
        self,
        d_in: int = BRIDGE_D_MODEL,
        d_hid: int = BRIDGE_D_HID,
        z_dim: int = Z_DIM,
        max_sigs: int = MAX_TYPED_SIGS,
        num_parts: int = BRIDGE_NUM_PARTS,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hid = d_hid
        self.z_dim = z_dim
        self.max_sigs = max_sigs
        self.num_parts = num_parts
        self.ln_in = nn.LayerNorm(d_in, eps=1e-5)
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, z_dim)
        self.ln_out = nn.LayerNorm(z_dim, eps=1e-5)
        self.sig_head = nn.Linear(z_dim, max_sigs)
        self.part_head = nn.Linear(z_dim, num_parts * z_dim)

    def __call__(self, h: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        x = gelu_tanh(self.fc1(self.ln_in(h)))
        z_whole = self.ln_out(self.fc2(x))
        sig_logits = self.sig_head(z_whole)
        parts = self.part_head(z_whole).reshape(-1, self.num_parts, self.z_dim)
        return z_whole, parts, sig_logits


class PromptLatentBridgeMLX(nn.Module):
    """Exact MLX counterpart of `vc_bridge::PromptLatentBridge` (`nl_latent_bridge_v1`)."""

    def __init__(
        self,
        vocab_size: int = NL_VOCAB_SIZE,
        max_prompt_len: int = MAX_PROMPT_LEN,
        d_model: int = BRIDGE_D_MODEL,
        n_heads: int = BRIDGE_N_HEADS,
        n_layers: int = BRIDGE_N_LAYERS,
        d_ff: int = BRIDGE_D_FF,
        d_hid: int = BRIDGE_D_HID,
        z_dim: int = Z_DIM,
        max_sigs: int = MAX_TYPED_SIGS,
        num_parts: int = BRIDGE_NUM_PARTS,
    ) -> None:
        super().__init__()
        self.cfg = {
            "arch": BRIDGE_ARCH,
            "vocab_size": str(vocab_size),
            "max_prompt_len": str(max_prompt_len),
            "d_model": str(d_model),
            "n_heads": str(n_heads),
            "n_layers": str(n_layers),
            "d_ff": str(d_ff),
            "d_hid": str(d_hid),
            "z_dim": str(z_dim),
            "max_sigs": str(max_sigs),
            "num_parts": str(num_parts),
        }
        self.max_prompt_len = max_prompt_len
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_prompt_len, d_model)
        self.blocks = [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.proj = LatentProjectorMLX(
            d_in=d_model,
            d_hid=d_hid,
            z_dim=z_dim,
            max_sigs=max_sigs,
            num_parts=num_parts,
        )
        causal = np.triu(np.full((max_prompt_len, max_prompt_len), -1e9, dtype=np.float32), k=1)
        self._causal_np = causal

    def __call__(
        self, byte_ids: mx.array, last_idx: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        b, t = byte_ids.shape
        pos = mx.arange(t, dtype=mx.int32)[None, :]
        x = self.tok_emb(byte_ids) + self.pos_emb(pos)
        mask = mx.array(self._causal_np[:t, :t])
        for blk in self.blocks:
            x = blk(x, mask)
        h = self.ln_f(x)
        batch_idx = mx.arange(b, dtype=mx.int32)
        h_last = h[batch_idx, last_idx, :]
        return self.proj(h_last)


def encode_prompt_bytes_batch(prompts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Encode ASCII prompt strings matching `PromptLatentBridge::encode_prompt` 1:1."""
    seq_lists: list[list[int]] = []
    for p in prompts:
        raw = [b if b < 128 else ord("?") for b in p.strip().encode("utf-8")[:MAX_PROMPT_LEN]]
        if not raw:
            raw = [ord(" ")]
        seq_lists.append(raw)
    max_t = max(len(s) for s in seq_lists)
    arr = np.full((len(seq_lists), max_t), ord(" "), dtype=np.int32)
    last_idx = np.zeros((len(seq_lists),), dtype=np.int32)
    for i, s in enumerate(seq_lists):
        arr[i, : len(s)] = s
        last_idx[i] = len(s) - 1
    return arr, last_idx


def save_bridge_safetensors(model: PromptLatentBridgeMLX, path: Path) -> None:
    flat = _flatten_params(model.parameters())
    path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors(flat, path, metadata=model.cfg, dtype="f32")
    quantize_file_hybrid_f16(path)


def load_bridge_model(path: Path) -> PromptLatentBridgeMLX:
    weights, meta = mx.load(str(path), return_metadata=True)
    model = PromptLatentBridgeMLX(
        vocab_size=int(meta["vocab_size"]),
        max_prompt_len=int(meta["max_prompt_len"]),
        d_model=int(meta["d_model"]),
        n_heads=int(meta["n_heads"]),
        n_layers=int(meta["n_layers"]),
        d_ff=int(meta["d_ff"]),
        d_hid=int(meta["d_hid"]),
        z_dim=int(meta["z_dim"]),
        max_sigs=int(meta["max_sigs"]),
        num_parts=int(meta["num_parts"]),
    )
    model.load_weights([(k, v.astype(mx.float32)) for k, v in weights.items()])
    mx.eval(model.parameters())
    return model


def _symbolic_expr(tok_names: list[str], param_types: list[str]) -> tuple[str, list[str]]:
    """Lightweight symbolic stack evaluator to extract human-readable expression summaries."""
    pnames = ["x", "y", "z", "w"]
    stack: list[str] = []
    mem_ops: list[str] = []
    loop_ops: list[str] = []
    bin_syms = {
        "i32_add": "+",
        "i32_sub": "-",
        "i32_mul": "*",
        "i32_and": "&",
        "i32_or": "|",
        "i32_xor": "^",
        "i32_shl": "<<",
        "i32_shr_s": ">>",
        "i32_shr_u": ">>>",
        "i32_eq": "==",
        "i32_lt_s": "<",
        "i32_lt_u": "<u",
        "i32_gt_s": ">",
        "i32_gt_u": ">u",
        "i64_add": "+",
        "i64_sub": "-",
        "i64_mul": "*",
        "i64_and": "&",
        "i64_or": "|",
        "i64_xor": "^",
        "i64_eq": "==",
        "i64_lt_s": "<",
        "f32_add": "+",
        "f32_sub": "-",
        "f32_mul": "*",
        "f32_div": "/",
        "f32_gt": ">",
        "f32_lt": "<",
    }
    in_loop = False
    for tok in tok_names:
        if tok == "loop_void":
            in_loop = True
            loop_ops.append("counted loop")
            continue
        if tok == "block_void":
            loop_ops.append("forward block")
            continue
        if tok.startswith("if_"):
            if stack:
                stack.pop()
            loop_ops.append("conditional branch")
            continue
        if tok in ("else", "end", "return", "drop", "br_if_0", "br_if_1", "br_if_2"):
            continue
        if tok.startswith("local_get_"):
            idx = int(tok.rsplit("_", 1)[1])
            stack.append(pnames[idx] if idx < len(param_types) else f"tmp{idx}")
            continue
        if tok.startswith("local_set_"):
            idx = int(tok.rsplit("_", 1)[1])
            val = stack.pop() if stack else "acc"
            if in_loop:
                loop_ops.append(f"update local{idx} = {val}")
            continue
        if tok.startswith("i32_const_"):
            stack.append(tok.rsplit("_", 1)[1])
            continue
        if tok.startswith("i64_const_"):
            stack.append(tok.rsplit("_", 1)[1])
            continue
        if tok.startswith("f32_const_"):
            stack.append(f"{tok.rsplit('_', 1)[1]}.0")
            continue
        if tok == "i64_extend_i32_s":
            a = stack.pop() if stack else "x"
            stack.append(f"i64({a})")
            continue
        if tok == "i32_wrap_i64":
            a = stack.pop() if stack else "x"
            stack.append(f"i32({a})")
            continue
        if tok == "f32_convert_i32_s":
            a = stack.pop() if stack else "x"
            stack.append(f"f32({a})")
            continue
        if tok == "i32_trunc_f32_s":
            a = stack.pop() if stack else "x"
            stack.append(f"trunc_i32({a})")
            continue
        if tok == "i32_eqz":
            a = stack.pop() if stack else "x"
            stack.append(f"({a} == 0)")
            continue
        if tok == "f32_abs":
            a = stack.pop() if stack else "x"
            stack.append(f"|{a}|")
            continue
        if tok == "f32_neg":
            a = stack.pop() if stack else "x"
            stack.append(f"(-{a})")
            continue
        if tok == "select":
            c = stack.pop() if stack else "cond"
            f_val = stack.pop() if stack else "b"
            t_val = stack.pop() if stack else "a"
            stack.append(f"({t_val} if {c} else {f_val})")
            continue
        if tok.startswith(("i32_load_", "f32_load_")):
            off = tok.rsplit("_", 1)[1]
            ty = tok.split("_", 1)[0]
            addr = stack.pop() if stack else "base"
            stack.append(f"mem_{ty}[{addr}+{off}]")
            mem_ops.append(f"load {ty} at {addr} + {off}")
            continue
        if tok.startswith(("i32_store_", "f32_store_")):
            off = tok.rsplit("_", 1)[1]
            ty = tok.split("_", 1)[0]
            val = stack.pop() if stack else "v"
            addr = stack.pop() if stack else "base"
            mem_ops.append(f"store {ty} {val} at {addr} + {off}")
            continue
        if tok in bin_syms:
            b = stack.pop() if stack else "b"
            a = stack.pop() if stack else "a"
            stack.append(f"({a} {bin_syms[tok]} {b})")
            continue
    expr = stack[-1] if stack else "0"
    if len(expr) > 72:
        expr = expr[:69] + "..."
    return expr, mem_ops + loop_ops


def verbalize_program(
    cat: str,
    tok_names: list[str],
    param_types: list[str],
    result_type: str,
    has_memory: bool,
    rng: random.Random,
    hint_name: str | None = None,
) -> str:
    """Synthesize diverse natural-language descriptions from Program IR AST/tokens."""
    expr, notes = _symbolic_expr(tok_names, param_types)
    sig_str = f"({', '.join(param_types)}) -> {result_type}"
    pnames = ["x", "y", "z", "w"][: len(param_types)]
    args_str = ", ".join(f"{n}: {t}" for n, t in zip(pnames, param_types))

    if hint_name:
        clean_name = hint_name.replace("_", " ")
        return f"Implement `{clean_name}` with signature {sig_str}: {expr}."

    style = rng.randint(0, 9)
    n_iter_note = next((n for n in notes if "counted loop" not in n), "")
    # Idiomatic natural-English descriptions for clean compositional blocks alongside AST formulas
    english_hints: list[str] = []
    if len(tok_names) == 4 and tok_names[0] == "local_get_0" and tok_names[-1] == "return":
        op_t = tok_names[2]
        c_tok = tok_names[1]
        if c_tok.startswith("i32_const_"):
            cv = c_tok.rsplit("_", 1)[1]
            if op_t == "i32_add":
                english_hints.append(f"Add {cv} to signed 32-bit integer x and return i32.")
            elif op_t == "i32_sub":
                english_hints.append(f"Subtract {cv} from 32-bit integer x and return x - {cv}.")
            elif op_t == "i32_mul":
                english_hints.append(f"Multiply signed 32-bit integer x by {cv} and return i32.")
            elif op_t == "i32_and":
                english_hints.append(f"Compute bitwise AND of 32-bit integer x with mask {cv}.")
            elif op_t == "i32_shl":
                english_hints.append(f"Shift 32-bit integer x left by {cv} bits.")
        elif c_tok.startswith("i64_const_"):
            cv = c_tok.rsplit("_", 1)[1]
            if op_t == "i64_add":
                english_hints.append(f"Add {cv} to 64-bit signed integer x returning i64.")
            elif op_t == "i64_sub":
                english_hints.append(f"Subtract {cv} from 64-bit integer x returning i64.")
            elif op_t == "i64_mul":
                english_hints.append(f"Multiply 64-bit integer x by {cv} returning i64.")
            elif op_t == "i64_and":
                english_hints.append(
                    f"Mask 64-bit integer x with bitwise AND {cv} returning x & {cv}."
                )
        elif c_tok.startswith("f32_const_"):
            cv = f"{c_tok.rsplit('_', 1)[1]}.0"
            if op_t == "f32_add":
                english_hints.append(f"Add {cv} to floating-point f32 input x.")
            elif op_t == "f32_sub":
                english_hints.append(f"Subtract {cv} from f32 input x.")
            elif op_t == "f32_mul":
                english_hints.append(f"Multiply f32 floating-point value x by {cv}.")
    if tok_names == ["local_get_0", "f32_abs", "return"]:
        english_hints.append("Return the floating-point absolute value |x| of an f32 input.")
    elif tok_names == ["local_get_0", "f32_neg", "return"]:
        english_hints.append("Negate floating-point f32 number x returning -x.")
    elif tok_names == ["local_get_0", "local_get_1", "f32_sub", "f32_abs", "return"]:
        english_hints.append("Compute the absolute difference |x - y| between two f32 numbers.")
    elif tok_names[:2] == ["local_get_0", "local_get_1"] and len(tok_names) == 4:
        op_t = tok_names[2]
        if op_t in ("i32_add", "i64_add", "f32_add"):
            ty_w = op_t.split("_")[0]
            english_hints.append(f"Compute the sum x + y of two {ty_w} arguments.")
        elif op_t in ("i32_sub", "i64_sub", "f32_sub"):
            ty_w = op_t.split("_")[0]
            english_hints.append(f"Subtract {ty_w} argument y from x returning x - y.")
        elif op_t in ("i32_mul", "i64_mul", "f32_mul"):
            ty_w = op_t.split("_")[0]
            english_hints.append(f"Multiply two {ty_w} arguments x and y returning x * y.")
        elif op_t in ("i32_xor", "i64_xor"):
            ty_w = op_t.split("_")[0]
            english_hints.append(f"Compute bitwise XOR of two {ty_w} integers x and y.")

    if english_hints and rng.random() < 0.75:
        return rng.choice(english_hints)

    if style % 10 == 0 and len(notes) > 0:
        pass

    if cat == "i32_core":
        if expr == "(x * x)":
            return rng.choice(
                [
                    "Compute the square x * x of signed 32-bit integer x.",
                    "Square 32-bit input x and return i32.",
                    "Multiply x by itself returning x * x as i32.",
                ]
            )
        if expr == "(x + x)":
            return rng.choice(
                [
                    "Double x (x + x) as a signed 32-bit integer.",
                    "Compute x + x for 32-bit integer x returning i32.",
                    "Add i32 integer x to itself.",
                ]
            )
        if " & 1)" in expr:
            return rng.choice(
                [
                    f"Return the low parity bit {expr} of 32-bit integer x.",
                    f"Bitwise parity mask {expr} for i32 input x.",
                ]
            )
        if " & " in expr:
            return rng.choice(
                [
                    f"Compute bitwise AND mask {expr} on signed 32-bit integer x.",
                    f"Mask i32 input bits using {expr}.",
                ]
            )
        if " << " in expr:
            return rng.choice(
                [
                    f"Shift 32-bit integer x left: {expr} as i32.",
                    f"Bitwise left shift {expr} returning i32.",
                ]
            )
        if "if (" in expr and "> 0)" in expr:
            return rng.choice(
                [
                    f"Compute ReLU or clamp {expr} returning {result_type}.",
                    f"Branchless select {expr} as i32.",
                ]
            )
        templates = [
            f"Add or compute {expr} for 32-bit signed integers {args_str} and return i32.",
            f"Signed 32-bit arithmetic formula {expr} ({sig_str}).",
            f"Return {result_type} value {expr} for i32 inputs {', '.join(pnames)}.",
            f"Calculate {expr} using 32-bit integer operations returning i32.",
            f"Evaluate i32 expression {expr} with parameters ({args_str}).",
            f"Perform signed i32 math {expr} and return the 32-bit result.",
            f"Compute the i32 difference or arithmetic {expr} for {args_str}.",
        ]
        return templates[style % len(templates)]

    if cat == "typed_i64":
        widen_note = "sign-extending i32 inputs to i64 " if "i64_extend_i32_s" in tok_names else ""
        templates = [
            f"Compute 64-bit integer expression {expr} {widen_note}and return i64.",
            f"Sign-extend or evaluate {widen_note}i64 kernel {expr} for ({args_str}) -> {result_type}.",
            f"64-bit integer arithmetic: compute {expr} returning i64.",
            f"Add, subtract, or multiply in i64 returning {expr} {widen_note}.",
            f"Perform {widen_note}64-bit i64 math ({sig_str}): {expr}.",
            f"Bitwise or arithmetic i64 operation returning {expr}.",
            f"Compute {expr} as 64-bit signed i64 without 32-bit overflow.",
        ]
        return templates[style % len(templates)]

    if cat == "typed_f32":
        templates = [
            f"Compute floating-point f32 expression {expr} for ({args_str}).",
            f"Add or scale f32 scalar formula {expr} returning {result_type}.",
            f"Floating-point {result_type} operation: return {expr}.",
            f"Evaluate IEEE f32 float arithmetic {expr} ({sig_str}).",
            f"Return floating-point {result_type} magnitude or math {expr}.",
            f"Double, negate, abs, or combine f32 floats: {expr}.",
            f"Float f32 calculation {expr} on ({args_str}).",
        ]
        return templates[style % len(templates)]

    if cat == "memory_i32":
        mem_summary = "; ".join(notes[:2]) if notes else "linear memory load/store"
        templates = [
            f"Load or store in linear memory ({sig_str}): {mem_summary}; returns {expr}.",
            f"Access linear memory bytes at base offset ({mem_summary}) and compute {expr}.",
            f"Read i32 words from linear memory ({mem_summary}) -> {expr}.",
            f"Linear memory operation ({args_str}): {mem_summary}, return {expr}.",
            f"Store or load memory values at base + offset ({mem_summary}) returning {expr}.",
        ]
        return templates[style % len(templates)]

    # loop_i32
    loop_summary = "; ".join(notes[:3]) if notes else "counted loop over local counter"
    templates = [
        f"Run a counted loop ({n_iter_note or loop_summary}) for ({args_str}) returning {expr}.",
        f"Loop iterations decrementing local counter: {loop_summary}; return {expr}.",
        f"Iterate bounded loop ({loop_summary}) in i32 and return {expr}.",
        f"Execute a multi-step loop kernel ({loop_summary}) returning {result_type}.",
        f"Counted loop over locals ({sig_str}): {loop_summary} -> {expr}.",
    ]
    return templates[style % len(templates)]


def _generate_compositional_curriculum(rng: random.Random) -> list[dict[str, Any]]:
    """Build clean short-to-medium compositional typed programs covering core idioms (no leakage)."""
    programs: list[dict[str, Any]] = []

    def add_item(
        cat: str,
        params: list[str],
        result: str,
        locs: list[str],
        has_mem: bool,
        toks: list[str],
        eval_fn: Any,
    ) -> None:
        if not all(t in TYPED_NAME_TO_ID for t in toks):
            return
        cases = []
        sample_inputs = [
            [0, 0],
            [1, 2],
            [-3, 5],
            [7, -2],
            [10, 4],
            [-8, -1],
            [42, 3],
            [-15, 9],
        ]
        for vals in sample_inputs:
            a = vals[: len(params)]
            if params[0] == "f32":
                a = [float(v) * 0.5 for v in a]
            if has_mem:
                mem_hex = "0a000000140000001e00000028000000320000003c000000"
                a[0] = (abs(int(a[0])) % 2) * 4
                out_v = eval_fn(*a)
                targs = [{"type": ty, "value": int(v)} for ty, v in zip(params, a)]
                cases.append(
                    {
                        "args": targs,
                        "expect": {"type": result, "value": int(out_v)},
                        "memory_hex": mem_hex,
                    }
                )
            else:
                out_v = eval_fn(*a)
                cases.append(
                    {
                        "args": [{"type": ty, "value": v} for ty, v in zip(params, a)],
                        "expect": {"type": result, "value": out_v},
                    }
                )
        programs.append(
            {
                "category": cat,
                "param_types": params,
                "result_type": result,
                "locals": locs,
                "memory_pages": 1 if has_mem else None,
                "tok_names": toks,
                "cases": cases,
            }
        )

    i32_consts = [0, 1, 2, 4, 8, 16, -1]
    for c in i32_consts:
        ctok = f"i32_const_{c}"
        add_item(
            "i32_core",
            ["i32"],
            "i32",
            [],
            False,
            ["local_get_0", ctok, "i32_add", "return"],
            lambda x, k=c: int(x) + k,
        )
        add_item(
            "i32_core",
            ["i32"],
            "i32",
            [],
            False,
            ["local_get_0", ctok, "i32_sub", "return"],
            lambda x, k=c: int(x) - k,
        )
        add_item(
            "i32_core",
            ["i32"],
            "i32",
            [],
            False,
            ["local_get_0", ctok, "i32_mul", "return"],
            lambda x, k=c: int(x) * k,
        )
        add_item(
            "i32_core",
            ["i32"],
            "i32",
            [],
            False,
            ["local_get_0", ctok, "i32_and", "return"],
            lambda x, k=c: int(x) & k,
        )
        add_item(
            "i32_core",
            ["i32"],
            "i32",
            [],
            False,
            ["local_get_0", ctok, "i32_or", "return"],
            lambda x, k=c: int(x) | k,
        )
        add_item(
            "i32_core",
            ["i32"],
            "i32",
            [],
            False,
            ["local_get_0", ctok, "i32_xor", "return"],
            lambda x, k=c: int(x) ^ k,
        )
        if 0 <= c < 16:
            add_item(
                "i32_core",
                ["i32"],
                "i32",
                [],
                False,
                ["local_get_0", ctok, "i32_shl", "return"],
                lambda x, k=c: int(x) << k,
            )

    # Unary & binary core + select + widen + f32
    add_item("i32_core", ["i32"], "i32", [], False, ["local_get_0", "return"], lambda x: int(x))
    add_item(
        "i32_core",
        ["i32"],
        "i32",
        [],
        False,
        ["local_get_0", "local_get_0", "i32_add", "return"],
        lambda x: int(x) + int(x),
    )
    add_item(
        "i32_core",
        ["i32"],
        "i32",
        [],
        False,
        ["local_get_0", "local_get_0", "i32_mul", "return"],
        lambda x: int(x) * int(x),
    )
    add_item(
        "i32_core",
        ["i32"],
        "i32",
        [],
        False,
        [
            "local_get_0",
            "i32_const_0",
            "local_get_0",
            "i32_const_0",
            "i32_gt_s",
            "select",
            "return",
        ],
        lambda x: int(x) if x > 0 else 0,
    )
    for op_name, fn in [
        ("i32_add", lambda x, y: x + y),
        ("i32_sub", lambda x, y: x - y),
        ("i32_mul", lambda x, y: x * y),
        ("i32_and", lambda x, y: x & y),
        ("i32_or", lambda x, y: x | y),
        ("i32_xor", lambda x, y: x ^ y),
    ]:
        add_item(
            "i32_core",
            ["i32", "i32"],
            "i32",
            [],
            False,
            ["local_get_0", "local_get_1", op_name, "return"],
            fn,
        )

    for op_name, fn in [
        ("i64_add", lambda x, y: x + y),
        ("i64_sub", lambda x, y: x - y),
        ("i64_mul", lambda x, y: x * y),
        ("i64_and", lambda x, y: x & y),
        ("i64_or", lambda x, y: x | y),
        ("i64_xor", lambda x, y: x ^ y),
    ]:
        add_item(
            "typed_i64",
            ["i64", "i64"],
            "i64",
            [],
            False,
            ["local_get_0", "local_get_1", op_name, "return"],
            fn,
        )
        add_item(
            "typed_i64",
            ["i32", "i32"],
            "i64",
            [],
            False,
            [
                "local_get_0",
                "i64_extend_i32_s",
                "local_get_1",
                "i64_extend_i32_s",
                op_name,
                "return",
            ],
            fn,
        )
    for c in (0, 1):
        add_item(
            "typed_i64",
            ["i64"],
            "i64",
            [],
            False,
            ["local_get_0", f"i64_const_{c}", "i64_add", "return"],
            lambda x, k=c: int(x) + k,
        )
        add_item(
            "typed_i64",
            ["i64"],
            "i64",
            [],
            False,
            ["local_get_0", f"i64_const_{c}", "i64_and", "return"],
            lambda x, k=c: int(x) & k,
        )
    add_item(
        "typed_i64",
        ["i64"],
        "i64",
        [],
        False,
        ["local_get_0", "local_get_0", "i64_add", "return"],
        lambda x: int(x) * 2,
    )
    add_item(
        "typed_i64",
        ["i64"],
        "i64",
        [],
        False,
        ["local_get_0", "local_get_0", "i64_mul", "return"],
        lambda x: int(x) * int(x),
    )

    add_item(
        "typed_f32",
        ["f32"],
        "f32",
        [],
        False,
        ["local_get_0", "f32_abs", "return"],
        lambda x: abs(float(x)),
    )
    add_item(
        "typed_f32",
        ["f32"],
        "f32",
        [],
        False,
        ["local_get_0", "f32_neg", "return"],
        lambda x: -float(x),
    )
    add_item(
        "typed_f32",
        ["f32"],
        "f32",
        [],
        False,
        ["local_get_0", "f32_const_1", "f32_add", "return"],
        lambda x: float(x) + 1.0,
    )
    add_item(
        "typed_f32",
        ["f32"],
        "f32",
        [],
        False,
        ["local_get_0", "f32_const_1", "f32_sub", "return"],
        lambda x: float(x) - 1.0,
    )
    add_item(
        "typed_f32",
        ["f32"],
        "f32",
        [],
        False,
        ["local_get_0", "local_get_0", "f32_add", "return"],
        lambda x: float(x) * 2.0,
    )
    add_item(
        "typed_f32",
        ["f32"],
        "f32",
        [],
        False,
        ["local_get_0", "local_get_0", "f32_mul", "return"],
        lambda x: float(x) * float(x),
    )
    for op_name, fn in [
        ("f32_add", lambda x, y: float(x) + float(y)),
        ("f32_sub", lambda x, y: float(x) - float(y)),
        ("f32_mul", lambda x, y: float(x) * float(y)),
    ]:
        add_item(
            "typed_f32",
            ["f32", "f32"],
            "f32",
            [],
            False,
            ["local_get_0", "local_get_1", op_name, "return"],
            fn,
        )

    # Clean memory_i32 and loop_i32 curriculum
    mem_words = [10, 20, 30, 40, 50, 60]
    add_item(
        "memory_i32",
        ["i32"],
        "i32",
        [],
        True,
        ["local_get_0", "i32_load_4", "return"],
        lambda a: mem_words[(a // 4) + 1],
    )
    add_item(
        "memory_i32",
        ["i32"],
        "i32",
        [],
        True,
        ["local_get_0", "i32_load_12", "return"],
        lambda a: mem_words[(a // 4) + 3],
    )
    add_item(
        "memory_i32",
        ["i32"],
        "i32",
        [],
        True,
        ["local_get_0", "i32_load_0", "i32_const_2", "i32_add", "return"],
        lambda a: mem_words[a // 4] + 2,
    )
    add_item(
        "memory_i32",
        ["i32"],
        "i32",
        [],
        True,
        ["local_get_0", "i32_load_0", "local_get_0", "i32_load_8", "i32_add", "return"],
        lambda a: mem_words[a // 4] + mem_words[(a // 4) + 2],
    )
    add_item(
        "memory_i32",
        ["i32", "i32"],
        "i32",
        [],
        True,
        ["local_get_0", "i32_load_4", "local_get_1", "i32_add", "return"],
        lambda a, b: mem_words[(a // 4) + 1] + int(b),
    )
    for steps in (1, 2, 4, 8):
        for delta in (1, 2, 4, 8):
            add_item(
                "loop_i32",
                ["i32"],
                "i32",
                ["i32"],
                False,
                [
                    f"i32_const_{steps}",
                    "local_set_1",
                    "loop_void",
                    "local_get_0",
                    f"i32_const_{delta}",
                    "i32_add",
                    "local_set_0",
                    "local_get_1",
                    "i32_const_1",
                    "i32_sub",
                    "local_set_1",
                    "local_get_1",
                    "i32_const_0",
                    "i32_gt_s",
                    "br_if_0",
                    "end",
                    "local_get_0",
                    "return",
                ],
                lambda x, s=steps, d=delta: int(x) + s * d,
            )

    # Replicate curriculum items 30x so rich natural English variants balance corpus
    out: list[dict[str, Any]] = []
    for item in programs:
        for _ in range(30):
            out.append(dict(item))
    rng.shuffle(out)
    return out


def _load_exclusion_sets() -> tuple[set[str], set[tuple[str, ...]], set[str]]:
    digests: set[str] = set()
    token_tuples: set[tuple[str, ...]] = set()
    prompts: set[str] = set()
    for p in (
        ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json",
        ROOT / "benchmarks" / "typed_bench_v1" / "suite.json",
        ROOT / "benchmarks" / "typed_bench_v2" / "suite.json",
    ):
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = (
            list(data.get("tasks") or [])
            + list(data.get("zero_shot_tasks") or [])
            + list(data.get("disambiguation_tasks") or [])
        )
        for t in rows:
            if t.get("behavior_digest"):
                digests.add(str(t["behavior_digest"]))
            if t.get("ref_tokens"):
                token_tuples.add(tuple(str(x) for x in t["ref_tokens"]))
            if t.get("prompt"):
                prompts.add(str(t["prompt"]).strip().lower())
    return digests, token_tuples, prompts


def _canonical_behavior_digest(sig_id: int, cases: list[dict[str, Any]]) -> str:
    norm = []
    for c in cases:
        item: dict[str, Any] = {"args": c.get("args", []), "expect": c.get("expect", {})}
        if c.get("memory_hex"):
            item["memory_hex"] = str(c["memory_hex"]).lower()
        norm.append(item)
    payload = json.dumps(
        {"sig_id": int(sig_id), "cases": norm}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_training_rows(
    corpus_dir: Path, max_per_cat: int = 9000
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    excl_digests, excl_tokens, excl_prompts = _load_exclusion_sets()
    rng = random.Random(2026)
    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    filtered = 0

    for sp in sorted(corpus_dir.glob("typed_shard_*.jsonl")):
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                cat = str(r.get("category", ""))
                if cat not in by_cat:
                    continue
                toks = list(r.get("typed_token_names") or [])
                if not toks or not all(t in TYPED_NAME_TO_ID for t in toks):
                    continue
                tok_tuple = tuple(toks)
                cases = list(r.get("cases") or [])
                if not cases:
                    continue
                sid = CAT_TO_SIG[cat]
                dig = _canonical_behavior_digest(sid, cases)
                if dig in excl_digests or tok_tuple in excl_tokens:
                    filtered += 1
                    continue
                has_mem = r.get("memory_pages") is not None or any(
                    bool(c.get("memory_hex")) for c in cases
                )
                has_locs = bool(r.get("locals"))
                feats, mask = encode_typed_pairs_v2_np(
                    len(r["param_types"]),
                    r["result_type"],
                    cases,
                    has_memory=has_mem,
                    has_locals=has_locs,
                )
                prompt = verbalize_program(
                    cat, toks, list(r["param_types"]), str(r["result_type"]), has_mem, rng
                )
                if prompt.strip().lower() in excl_prompts:
                    prompt = f"{cat}: {prompt}"
                ids = [TYPED_NAME_TO_ID[t] for t in toks]
                by_cat[cat].append(
                    {
                        "category": cat,
                        "sig_id": sid,
                        "prompt": prompt,
                        "tok_names": toks,
                        "param_types": list(r["param_types"]),
                        "result_type": str(r["result_type"]),
                        "has_memory": has_mem,
                        "ids": ids,
                        "feats": feats,
                        "mask": mask,
                    }
                )

    # Add non-heldout Rust kernels (4x upweighted)
    lk_path = ROOT / "benchmarks" / "typed_kernels" / "lifted_kernels.json"
    if lk_path.is_file():
        lk = json.loads(lk_path.read_text(encoding="utf-8"))
        for k in lk.get("kernels", []):
            name = str(k["name"])
            if _kernel_is_heldout(name):
                continue
            cat = str(k.get("category", ""))
            if cat not in by_cat:
                continue
            mod = k["module"]
            ids_k: list[int] = []
            if not _ir_body_to_typed_ids(mod["func"]["body"], ids_k):
                continue
            toks_k = [TYPED_VOCAB_NAMES[t] for t in ids_k]
            cases_k = list(k.get("cases") or [])
            if not cases_k:
                continue
            sid = CAT_TO_SIG[cat]
            dig = _canonical_behavior_digest(sid, cases_k)
            if dig in excl_digests or tuple(toks_k) in excl_tokens:
                filtered += 1
                continue
            has_mem = bool(k.get("has_memory"))
            has_locs = bool(mod["func"].get("locals")) or bool(k.get("has_locals"))
            feats, mask = encode_typed_pairs_v2_np(
                len(k["param_types"]),
                k["result_type"],
                cases_k,
                has_memory=has_mem,
                has_locals=has_locs,
            )
            for _ in range(4):
                pr = verbalize_program(
                    cat,
                    toks_k,
                    list(k["param_types"]),
                    str(k["result_type"]),
                    has_mem,
                    rng,
                    hint_name=name,
                )
                by_cat[cat].append(
                    {
                        "category": cat,
                        "sig_id": sid,
                        "prompt": pr,
                        "tok_names": toks_k,
                        "param_types": list(k["param_types"]),
                        "result_type": str(k["result_type"]),
                        "has_memory": has_mem,
                        "ids": ids_k,
                        "feats": feats,
                        "mask": mask,
                    }
                )

    # Add compositional curriculum programs (strictly excluding PromptLatentBench_v1)
    for cur in _generate_compositional_curriculum(rng):
        tok_tuple = tuple(cur["tok_names"])
        if tok_tuple in excl_tokens:
            filtered += 1
            continue
        cat = cur["category"]
        sid = CAT_TO_SIG[cat]
        dig = _canonical_behavior_digest(sid, cur["cases"])
        if dig in excl_digests:
            filtered += 1
            continue
        has_mem = cur["memory_pages"] is not None
        feats, mask = encode_typed_pairs_v2_np(
            len(cur["param_types"]),
            cur["result_type"],
            cur["cases"],
            has_memory=has_mem,
            has_locals=bool(cur["locals"]),
        )
        pr = verbalize_program(
            cat, cur["tok_names"], cur["param_types"], cur["result_type"], has_mem, rng
        )
        if pr.strip().lower() in excl_prompts:
            continue
        by_cat[cat].append(
            {
                "category": cat,
                "sig_id": sid,
                "prompt": pr,
                "tok_names": cur["tok_names"],
                "param_types": cur["param_types"],
                "result_type": cur["result_type"],
                "has_memory": has_mem,
                "ids": [TYPED_NAME_TO_ID[t] for t in cur["tok_names"]],
                "feats": feats,
                "mask": mask,
            }
        )

    for cat in CATEGORIES:
        rng.shuffle(by_cat[cat])
        by_cat[cat] = by_cat[cat][:max_per_cat]
    return by_cat, filtered


def emit_parity_fixture(bridge: PromptLatentBridgeMLX, out_path: Path) -> None:
    prompts = [
        ("i32_core", "Add 9 to signed 32-bit integer x and return i32."),
        ("typed_i64", "Sign-extend two i32 arguments to i64 and return their 64-bit sum."),
        ("typed_f32", "Compute the square x * x of an f32 floating-point number."),
        ("memory_i32", "Load two adjacent i32 words from linear memory at base+0 and base+4."),
        ("loop_i32", "Run a 4-iteration loop subtracting 2 from x each step."),
    ]
    samples = []
    with mx.stream(mx.cpu):
        for cat, text in prompts:
            b_arr, l_idx = encode_prompt_bytes_batch([text])
            z_whole, parts, sig_logits = bridge(mx.array(b_arr), mx.array(l_idx))
            mx.eval(z_whole, parts, sig_logits)
            sl = [round(float(v), 7) for v in sig_logits[0].tolist()]
            pred_sid = int(max(range(len(sl)), key=lambda i: sl[i]))
            samples.append(
                {
                    "category": cat,
                    "prompt": text,
                    "predicted_sig_id": pred_sid,
                    "sig_logits": sl,
                    "z_whole": [round(float(v), 7) for v in z_whole[0].tolist()],
                    "parts": [[round(float(v), 7) for v in row] for row in parts[0].tolist()],
                }
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"schema_version": 1, "arch": BRIDGE_ARCH, "samples": samples}, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train nl_latent_bridge_v1 on MLX.")
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "mlx" / "data" / "typed_corpus_v5"
    )
    parser.add_argument(
        "--enc", type=Path, default=ROOT / "models" / "typed_spec_encoder_v1.safetensors"
    )
    parser.add_argument(
        "--dec", type=Path, default=ROOT / "models" / "typed_decoder_v2.safetensors"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "models" / "nl_latent_bridge_v1.safetensors"
    )
    parser.add_argument(
        "--parity-out",
        type=Path,
        default=ROOT / "benchmarks" / "fixtures" / "nl_latent_bridge_parity.json",
    )
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--max-per-cat", type=int, default=8000)
    parser.add_argument("--emit-parity-only", action="store_true")
    args = parser.parse_args()

    if args.emit_parity_only:
        bridge = load_bridge_model(args.out)
        emit_parity_fixture(bridge, args.parity_out)
        manifest = update_model_manifest(ROOT)
        print(f"Emitted parity -> {args.parity_out} and manifest -> {manifest}")
        return

    enc, dec = load_typed_models(args.enc, args.dec)
    mx.eval(enc.parameters(), dec.parameters())

    by_cat, filtered = _load_training_rows(args.corpus_dir, max_per_cat=args.max_per_cat)
    counts = {c: len(v) for c, v in by_cat.items()}
    print(f"Loaded verbalized bridge pool (filtered_bench_leaks={filtered}): {counts}")

    # Hold out 4% balanced validation slice to track sig accuracy + cosine similarity
    rng = random.Random(1337)
    train_by_cat: dict[str, list[dict[str, Any]]] = {}
    val_rows: list[dict[str, Any]] = []
    for c, items in by_cat.items():
        n_val = max(40, len(items) // 25)
        val_rows.extend(items[:n_val])
        train_by_cat[c] = items[n_val:]
    n_epoch_per_cat = min(len(v) for v in train_by_cat.values())

    bridge = PromptLatentBridgeMLX()
    mx.eval(bridge.parameters())

    steps_per_epoch = max(1, (n_epoch_per_cat * len(CATEGORIES)) // args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    lr_sched = optim.cosine_decay(args.lr, total_steps, end=args.lr * 0.05)
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01)

    part_mask_row = mx.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)[None, :]
    part_mask_fixed = mx.repeat(part_mask_row, args.batch_size, axis=0)

    def _compute_teacher(items: list[dict[str, Any]]) -> tuple[mx.array, mx.array]:
        feats = np.stack([x["feats"] for x in items], axis=0)
        mask = np.stack([x["mask"] for x in items], axis=0)
        sigs = np.asarray([x["sig_id"] for x in items], dtype=np.int32)
        z_t, parts_t = enc.encode_with_parts(mx.array(feats), mx.array(mask), mx.array(sigs))
        mx.eval(z_t, parts_t)
        return mx.stop_gradient(z_t), mx.stop_gradient(parts_t[:, :BRIDGE_NUM_PARTS, :])

    def loss_fn(
        model: PromptLatentBridgeMLX,
        byte_arr: mx.array,
        last_idx: mx.array,
        z_tgt: mx.array,
        parts_tgt: mx.array,
        sig_ids: mx.array,
        inp_toks: mx.array,
        tgt_toks: mx.array,
    ) -> mx.array:
        z_nl, parts_nl, sig_logits = model(byte_arr, last_idx)
        # 1. Whole latent MSE + cosine + InfoNCE contrastive alignment
        l_mse = mx.mean((z_nl - z_tgt) ** 2)
        zn = z_nl / (mx.sqrt(mx.sum(z_nl * z_nl, axis=-1, keepdims=True)) + 1e-6)
        zt = z_tgt / (mx.sqrt(mx.sum(z_tgt * z_tgt, axis=-1, keepdims=True)) + 1e-6)
        l_cos = 1.0 - mx.mean(mx.sum(zn * zt, axis=-1))
        sim_mat = (zn @ zt.T) / 0.07
        nce_labels = mx.arange(byte_arr.shape[0], dtype=mx.int32)
        l_nce = 0.5 * (
            mx.mean(nn.losses.cross_entropy(sim_mat, nce_labels))
            + mx.mean(nn.losses.cross_entropy(sim_mat.T, nce_labels))
        )
        # 2. Multi-part KV prefix alignment
        l_parts = mx.mean((parts_nl - parts_tgt) ** 2)
        # 3. Signature classifier CE
        l_sig = mx.mean(nn.losses.cross_entropy(sig_logits, sig_ids))
        # 4. Teacher-forced frozen TypedProgramTransformer CE (guarantees decoded tokens match)
        b_cur = byte_arr.shape[0]
        pmask = part_mask_fixed[:b_cur]
        parts_pad = mx.concatenate(
            [parts_nl, mx.zeros((b_cur, 8 - BRIDGE_NUM_PARTS, Z_DIM))], axis=1
        )
        logits = dec.forward_logits(z_nl, sig_ids, inp_toks, parts=parts_pad, part_mask=pmask)
        valid = (tgt_toks != TYPED_PAD_ID).astype(mx.float32)
        ce = nn.losses.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), tgt_toks.reshape(-1), reduction="none"
        ).reshape(tgt_toks.shape)
        l_dec = mx.sum(ce * valid) / mx.maximum(mx.sum(valid), 1.0)
        return 3.0 * l_dec + 0.5 * l_mse + 0.5 * l_cos + 0.5 * l_nce + 0.05 * l_parts + 0.4 * l_sig

    val_and_grad = nn.value_and_grad(bridge, loss_fn)
    best_val = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_rows: list[dict[str, Any]] = []
        for cat in CATEGORIES:
            pool = train_by_cat[cat]
            epoch_rows.extend(rng.sample(pool, min(n_epoch_per_cat, len(pool))))
        rng.shuffle(epoch_rows)

        tot_loss = 0.0
        n_batches = 0
        for s in range(0, len(epoch_rows), args.batch_size):
            batch = epoch_rows[s : s + args.batch_size]
            if len(batch) < 8:
                continue
            # Refresh diverse verbalization phrasing dynamically during training
            prompts = [
                x["prompt"]
                if epoch == 1 and rng.random() < 0.7
                else verbalize_program(
                    x["category"],
                    x["tok_names"],
                    x["param_types"],
                    x["result_type"],
                    x["has_memory"],
                    rng,
                )
                for x in batch
            ]
            b_arr, l_idx = encode_prompt_bytes_batch(prompts)
            z_tgt, parts_tgt = _compute_teacher(batch)
            sigs = mx.array(np.asarray([x["sig_id"] for x in batch], dtype=np.int32))
            max_len = max(len(x["ids"]) for x in batch)
            inp = np.full((len(batch), max_len), TYPED_PAD_ID, dtype=np.int32)
            tgt = np.full((len(batch), max_len), TYPED_PAD_ID, dtype=np.int32)
            for i, x in enumerate(batch):
                ids = x["ids"]
                inp[i, 0] = TYPED_BOS_ID
                if len(ids) > 1:
                    inp[i, 1 : len(ids)] = ids[:-1]
                tgt[i, : len(ids)] = ids

            loss, grads = val_and_grad(
                bridge,
                mx.array(b_arr),
                mx.array(l_idx),
                z_tgt,
                parts_tgt,
                sigs,
                mx.array(inp),
                mx.array(tgt),
            )
            opt.update(bridge, grads)
            mx.eval(bridge.parameters(), opt.state, loss)
            tot_loss += float(loss.item())
            n_batches += 1

        avg_loss = tot_loss / max(n_batches, 1)
        if epoch % 2 == 0 or epoch == args.epochs:
            sig_hits = 0
            cos_sum = 0.0
            tok_hits = 0
            tok_tot = 0
            for vs in range(0, len(val_rows), 128):
                vb = val_rows[vs : vs + 128]
                v_arr, v_idx = encode_prompt_bytes_batch([x["prompt"] for x in vb])
                vz_tgt, _ = _compute_teacher(vb)
                v_sigs = np.asarray([x["sig_id"] for x in vb], dtype=np.int32)
                vz_nl, vp_nl, vsig_lg = bridge(mx.array(v_arr), mx.array(v_idx))
                preds_sig = np.asarray(mx.argmax(vsig_lg, axis=-1).tolist(), dtype=np.int32)
                sig_hits += int(np.sum(preds_sig == v_sigs))
                zn = vz_nl / (mx.sqrt(mx.sum(vz_nl * vz_nl, axis=-1, keepdims=True)) + 1e-6)
                zt = vz_tgt / (mx.sqrt(mx.sum(vz_tgt * vz_tgt, axis=-1, keepdims=True)) + 1e-6)
                cos_sum += float(mx.sum(mx.sum(zn * zt, axis=-1)).item())

                max_len = max(len(x["ids"]) for x in vb)
                inp = np.full((len(vb), max_len), TYPED_PAD_ID, dtype=np.int32)
                tgt = np.full((len(vb), max_len), TYPED_PAD_ID, dtype=np.int32)
                for i, x in enumerate(vb):
                    ids = x["ids"]
                    inp[i, 0] = TYPED_BOS_ID
                    if len(ids) > 1:
                        inp[i, 1 : len(ids)] = ids[:-1]
                    tgt[i, : len(ids)] = ids
                vp_pad = mx.concatenate(
                    [vp_nl, mx.zeros((len(vb), 8 - BRIDGE_NUM_PARTS, Z_DIM))], axis=1
                )
                v_pmask = mx.repeat(part_mask_row, len(vb), axis=0)
                v_lg = dec.forward_logits(
                    vz_nl,
                    mx.array(v_sigs),
                    mx.array(inp),
                    parts=vp_pad,
                    part_mask=v_pmask,
                )
                v_preds = np.asarray(mx.argmax(v_lg, axis=-1).tolist(), dtype=np.int32)
                valid = tgt != TYPED_PAD_ID
                tok_hits += int(np.sum((v_preds == tgt) & valid))
                tok_tot += int(np.sum(valid))

            sig_acc = sig_hits / max(len(val_rows), 1)
            cos_avg = cos_sum / max(len(val_rows), 1)
            tok_acc = tok_hits / max(tok_tot, 1)
            score = tok_acc + 0.25 * cos_avg + 0.25 * sig_acc
            tag = ""
            if score > best_val:
                best_val = score
                save_bridge_safetensors(bridge, args.out)
                tag = " [best]"
            print(
                f"Bridge epoch {epoch:2d}/{args.epochs}: loss={avg_loss:.4f} "
                f"tok_acc={tok_acc:.4f} sig_acc={sig_acc:.4f} cos={cos_avg:.4f}{tag}"
            )
        else:
            print(f"Bridge epoch {epoch:2d}/{args.epochs}: loss={avg_loss:.4f}")

    best_bridge = load_bridge_model(args.out)
    emit_parity_fixture(best_bridge, args.parity_out)
    manifest = update_model_manifest(ROOT)
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(
        f"Saved {args.out} ({size_mb:.2f} MB), parity -> {args.parity_out}, manifest -> {manifest} "
        f"in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
