#!/usr/bin/env python3
"""Train the pure-Rust/MLX natural-language -> typed Wasm latent bridge (`nl_latent_bridge_v1`).

Implements semantic behavioral grounding (`arXiv:2612.26993` *Semantics over structure*) on top
of the frozen CAFT v2 typed Wasm latent space `(z_whole, parts, sig_logits)`:
  1. Multi-positive within-category hard-negative behavioral InfoNCE so `z_nl` resolves fine-grained
     operational semantics (`x + 2` vs `x - 2` vs `x << 2`) rather than coarse syntax/category stats.
  2. Rich semantic verbalization across `i32_core`, `typed_i64`, `typed_f32`, `memory_i32`, and
     counted `loop_i32` kernels paired with balanced compositional + corpus training pools.
  3. Built-in `--run-scrambled-control` negative control permuting `prompt -> (behavior, z_tgt)`
     within each category to verify that alignment depends strictly on semantic integrity.

Strict anti-leakage excludes all `PromptLatentBench_v1`, `TypedBench_v1`, and `TypedBench_v2`
programs by `(sig_id, behavior_digest)`, exact `ref_tokens`, and normalized `prompt`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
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
        self.drop = nn.Dropout(0.05)

    def __call__(self, h: mx.array, training: bool = False) -> tuple[mx.array, mx.array, mx.array]:
        x = gelu_tanh(self.fc1(self.ln_in(h)))
        if training:
            x = self.drop(x)
        z_whole = self.ln_out(self.fc2(x))
        sig_logits = self.sig_head(z_whole)
        parts = self.part_head(z_whole).reshape(-1, self.num_parts, self.z_dim)
        return z_whole, parts, sig_logits


class RemoryMemoryHeadMLX(nn.Module):
    """Exact MLX counterpart of `vc_bridge::RemoryMemoryHead` (`remory.*`, `arXiv:2610.11287`)."""

    def __init__(
        self,
        d_model: int = BRIDGE_D_MODEL,
        z_dim: int = Z_DIM,
        num_parts: int = BRIDGE_NUM_PARTS,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.z_dim = z_dim
        self.num_parts = num_parts
        self.queries = mx.random.normal((num_parts, d_model)) * 0.02
        self.cond_proj = nn.Linear(z_dim, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, z_dim)
        self.ln_out = nn.LayerNorm(z_dim, eps=1e-5)
        self.gate = nn.Linear(z_dim, z_dim)

    def __call__(
        self,
        h: mx.array,
        last_idx: mx.array,
        z_cond: mx.array,
        base_parts: mx.array,
    ) -> mx.array:
        b, t, _ = h.shape
        del b
        c = self.cond_proj(z_cond)
        q = self.queries[None, :, :] + c[:, None, :]
        ks = self.k_proj(h)
        vs = self.v_proj(h)
        scores = mx.matmul(q, mx.swapaxes(ks, 1, 2)) / math.sqrt(float(self.d_model))
        pos = mx.arange(t, dtype=mx.int32)[None, None, :]
        valid = pos <= last_idx[:, None, None]
        scores = mx.where(valid, scores, -1e9)
        attn = mx.softmax(scores, axis=-1)
        ctx = mx.matmul(attn, vs)
        r = self.ln_out(self.out_proj(ctx))
        return base_parts + mx.sigmoid(self.gate(r)) * r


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
        pool: str = "mean_last",
        use_remory: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = {
            "arch": BRIDGE_ARCH,
            "pool": pool,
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
            "remory_parts": "1" if use_remory else "0",
        }
        self.pool = pool
        self.max_prompt_len = max_prompt_len
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_prompt_len, d_model)
        self.drop = nn.Dropout(0.05)
        self.blocks = [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.proj = LatentProjectorMLX(
            d_in=d_model,
            d_hid=d_hid,
            z_dim=z_dim,
            max_sigs=max_sigs,
            num_parts=num_parts,
        )
        self.remory = (
            RemoryMemoryHeadMLX(d_model=d_model, z_dim=z_dim, num_parts=num_parts)
            if use_remory
            else None
        )
        causal = np.triu(np.full((max_prompt_len, max_prompt_len), -1e9, dtype=np.float32), k=1)
        self._causal_np = causal

    def encode_hidden(
        self, byte_ids: mx.array, last_idx: mx.array, training: bool = False
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        b, t = byte_ids.shape
        pos = mx.arange(t, dtype=mx.int32)[None, :]
        x = self.tok_emb(byte_ids) + self.pos_emb(pos)
        if training:
            x = self.drop(x)
        mask = mx.array(self._causal_np[:t, :t])
        for blk in self.blocks:
            x = blk(x, mask)
        h = self.ln_f(x)
        batch_idx = mx.arange(b, dtype=mx.int32)
        h_last = h[batch_idx, last_idx, :]
        if self.pool == "mean_last":
            valid_m = (pos <= last_idx[:, None]).astype(mx.float32)[:, :, None]
            h_mean = mx.sum(h * valid_m, axis=1) / mx.maximum(mx.sum(valid_m, axis=1), 1.0)
            h_pooled = 0.5 * h_mean + 0.5 * h_last
        else:
            h_pooled = h_last
        z_whole, base_parts, sig_logits = self.proj(h_pooled, training=training)
        return h, z_whole, base_parts, sig_logits

    def __call__(
        self,
        byte_ids: mx.array,
        last_idx: mx.array,
        training: bool = False,
        z_cond: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        h, z_whole, base_parts, sig_logits = self.encode_hidden(
            byte_ids, last_idx, training=training
        )
        if self.remory is not None:
            cond = z_whole if z_cond is None else z_cond
            parts = self.remory(h, last_idx, cond, base_parts)
        else:
            parts = base_parts
        return z_whole, parts, sig_logits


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
        pool=str(meta.get("pool", "last")),
        use_remory="remory.queries" in weights,
    )
    model.load_weights([(k, v.astype(mx.float32)) for k, v in weights.items()])
    mx.eval(model.parameters())
    return model


def _i32(v: int | float) -> int:
    return ((int(v) + 0x8000_0000) & 0xFFFF_FFFF) - 0x8000_0000


def _u32(v: int | float) -> int:
    return int(v) & 0xFFFF_FFFF


def _i64(v: int | float) -> int:
    return ((int(v) + 0x8000_0000_0000_0000) & 0xFFFF_FFFF_FFFF_FFFF) - 0x8000_0000_0000_0000


def _f32(v: int | float) -> float:
    return float(np.float32(v))


def _norm_probe_out(v: Any, result_type: str) -> Any:
    if result_type == "f32":
        fv = _f32(v)
        if np.isnan(fv):
            return ("nan",)
        if fv == 0.0:
            fv = 0.0
        return struct.unpack("<I", struct.pack("<f", fv))[0]
    if result_type == "i64":
        return _i64(v)
    return _i32(v)


def _eval_tokens_probe_signature(
    tok_names: list[str],
    param_types: list[str],
    result_type: str,
    has_memory: bool,
    sig_id: int,
) -> tuple[Any, ...] | None:
    """Evaluate typed token sequence on fixed probe inputs for semantic anti-leakage."""
    if not tok_names:
        return None
    # Precompute block/loop/if jump table
    jump_stack: list[tuple[int, str]] = []
    match_end: dict[int, int] = {}
    else_for_if: dict[int, int] = {}
    for idx, tok in enumerate(tok_names):
        if tok.startswith(("block_", "loop_")) or tok.startswith("if_"):
            kind = (
                "loop" if tok.startswith("loop_") else ("if" if tok.startswith("if_") else "block")
            )
            jump_stack.append((idx, kind))
        elif tok == "else":
            if not jump_stack or jump_stack[-1][1] != "if":
                return None
            if_pc, _ = jump_stack.pop()
            else_for_if[if_pc] = idx
            jump_stack.append((idx, "else"))
        elif tok == "end":
            if not jump_stack:
                return None
            open_pc, _ = jump_stack.pop()
            match_end[open_pc] = idx
    if jump_stack:
        return None

    probe_ints = [(-17, 5), (0, 0), (1, 2), (7, -3), (12, 4), (-8, -1)]
    probe_f32s = [(-2.5, 1.5), (0.0, 2.0), (1.5, -0.5), (3.25, 0.75), (-1.25, 4.0), (7.0, 3.0)]
    mem_base = [10, 20, 30, 40, 50, 60, 70, 80]

    outputs: list[Any] = []
    for p_i in range(6):
        locs: list[Any] = [0, 0, 0, 0, 0, 0, 0, 0]
        for slot, vt in enumerate(param_types):
            if vt == "f32":
                locs[slot] = _f32(probe_f32s[p_i][slot % 2])
            elif vt == "i64":
                locs[slot] = _i64(probe_ints[p_i][slot % 2])
            else:
                locs[slot] = _i32(probe_ints[p_i][slot % 2])
        if has_memory and param_types:
            locs[0] = (p_i % 3) * 4
            if len(param_types) >= 2 and any(
                k > 0 and tok_names[k - 1] == "local_get_1" and "_load_" in tok_names[k]
                for k in range(len(tok_names))
            ):
                locs[1] = ((p_i + 1) % 3) * 4

        mem = list(mem_base)
        stack: list[Any] = []
        frames: list[tuple[str, int, int]] = []
        pc = 0
        steps = 0
        ret_val: Any = None
        returned = False
        while pc < len(tok_names):
            steps += 1
            if steps > 512:
                return None
            tok = tok_names[pc]
            if tok == "return":
                ret_val = stack[-1] if stack else 0
                returned = True
                break
            if tok.startswith("local_get_"):
                stack.append(locs[int(tok.rsplit("_", 1)[1])])
            elif tok.startswith("local_set_"):
                if not stack:
                    return None
                locs[int(tok.rsplit("_", 1)[1])] = stack.pop()
            elif tok.startswith("i32_const_"):
                stack.append(_i32(int(tok.rsplit("_", 1)[1])))
            elif tok.startswith("i64_const_"):
                stack.append(_i64(int(tok.rsplit("_", 1)[1])))
            elif tok.startswith("f32_const_"):
                stack.append(_f32(float(tok.rsplit("_", 1)[1])))
            elif tok == "drop":
                if not stack:
                    return None
                stack.pop()
            elif tok == "select":
                if len(stack) < 3:
                    return None
                c = _i32(stack.pop())
                v2 = stack.pop()
                v1 = stack.pop()
                stack.append(v1 if c != 0 else v2)
            elif tok.startswith("block_"):
                frames.append(("block", pc, match_end[pc]))
            elif tok == "loop_void":
                frames.append(("loop", pc, match_end[pc]))
            elif tok.startswith("if_"):
                if not stack:
                    return None
                cond = _i32(stack.pop())
                end_pc = match_end.get(pc)
                if cond != 0:
                    ep = else_for_if.get(pc, end_pc)
                    if ep is None:
                        return None
                    frames.append(("if", pc, end_pc if end_pc is not None else ep))
                elif pc in else_for_if:
                    else_pc = else_for_if[pc]
                    frames.append(("if", else_pc, match_end[else_pc]))
                    pc = else_pc + 1
                    continue
                else:
                    if end_pc is None:
                        return None
                    pc = end_pc + 1
                    continue
            elif tok == "else":
                if not frames:
                    return None
                _, _, end_pc = frames.pop()
                pc = end_pc + 1
                continue
            elif tok == "end":
                if not frames:
                    ret_val = stack[-1] if stack else 0
                    returned = True
                    break
                frames.pop()
            elif tok.startswith("br_if_"):
                if not stack:
                    return None
                cond = _i32(stack.pop())
                depth = int(tok.rsplit("_", 1)[1])
                if cond != 0:
                    if depth >= len(frames):
                        ret_val = stack[-1] if stack else 0
                        returned = True
                        break
                    target_idx = len(frames) - 1 - depth
                    kind, open_pc, end_pc = frames[target_idx]
                    del frames[target_idx + (1 if kind == "loop" else 0) :]
                    pc = (open_pc + 1) if kind == "loop" else (end_pc + 1)
                    continue
            elif tok == "i64_extend_i32_s":
                if not stack:
                    return None
                stack.append(_i64(_i32(stack.pop())))
            elif tok == "i32_wrap_i64":
                if not stack:
                    return None
                stack.append(_i32(stack.pop()))
            elif tok == "f32_convert_i32_s":
                if not stack:
                    return None
                stack.append(_f32(_i32(stack.pop())))
            elif tok == "i32_trunc_f32_s":
                if not stack:
                    return None
                fv = float(stack.pop())
                if not np.isfinite(fv) or fv >= 2147483648.0 or fv < -2147483648.0:
                    return None
                stack.append(_i32(int(fv)))
            elif tok == "i32_eqz":
                if not stack:
                    return None
                stack.append(1 if _i32(stack.pop()) == 0 else 0)
            elif tok == "f32_abs":
                if not stack:
                    return None
                stack.append(_f32(abs(float(stack.pop()))))
            elif tok == "f32_neg":
                if not stack:
                    return None
                stack.append(_f32(-float(stack.pop())))
            elif tok.startswith("i32_load_"):
                if not stack:
                    return None
                addr = _u32(stack.pop()) + int(tok.rsplit("_", 1)[1])
                if addr % 4 != 0 or addr // 4 >= len(mem):
                    return None
                stack.append(_i32(mem[addr // 4]))
            elif tok.startswith("i32_store_"):
                if len(stack) < 2:
                    return None
                val = _i32(stack.pop())
                addr = _u32(stack.pop()) + int(tok.rsplit("_", 1)[1])
                if addr % 4 != 0 or addr // 4 >= len(mem):
                    return None
                mem[addr // 4] = val
            elif tok.startswith("f32_load_"):
                if not stack:
                    return None
                addr = _u32(stack.pop()) + int(tok.rsplit("_", 1)[1])
                if addr % 4 != 0 or addr // 4 >= len(mem):
                    return None
                stack.append(_f32(struct.unpack("<f", struct.pack("<i", mem[addr // 4]))[0]))
            elif tok.startswith("f32_store_"):
                if len(stack) < 2:
                    return None
                val = _f32(stack.pop())
                addr = _u32(stack.pop()) + int(tok.rsplit("_", 1)[1])
                if addr % 4 != 0 or addr // 4 >= len(mem):
                    return None
                mem[addr // 4] = struct.unpack("<i", struct.pack("<f", val))[0]
            elif tok in {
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
                "i32_lt_s",
                "i32_lt_u",
                "i32_gt_s",
                "i32_gt_u",
            }:
                if len(stack) < 2:
                    return None
                b_v, a_v = _i32(stack.pop()), _i32(stack.pop())
                sh = _u32(b_v) & 31
                if tok == "i32_add":
                    stack.append(_i32(a_v + b_v))
                elif tok == "i32_sub":
                    stack.append(_i32(a_v - b_v))
                elif tok == "i32_mul":
                    stack.append(_i32(a_v * b_v))
                elif tok == "i32_and":
                    stack.append(_i32(a_v & b_v))
                elif tok == "i32_or":
                    stack.append(_i32(a_v | b_v))
                elif tok == "i32_xor":
                    stack.append(_i32(a_v ^ b_v))
                elif tok == "i32_shl":
                    stack.append(_i32(a_v << sh))
                elif tok == "i32_shr_s":
                    stack.append(_i32(a_v >> sh))
                elif tok == "i32_shr_u":
                    stack.append(_i32(_u32(a_v) >> sh))
                elif tok == "i32_eq":
                    stack.append(1 if a_v == b_v else 0)
                elif tok == "i32_lt_s":
                    stack.append(1 if a_v < b_v else 0)
                elif tok == "i32_lt_u":
                    stack.append(1 if _u32(a_v) < _u32(b_v) else 0)
                elif tok == "i32_gt_s":
                    stack.append(1 if a_v > b_v else 0)
                elif tok == "i32_gt_u":
                    stack.append(1 if _u32(a_v) > _u32(b_v) else 0)
            elif tok in {
                "i64_add",
                "i64_sub",
                "i64_mul",
                "i64_and",
                "i64_or",
                "i64_xor",
                "i64_eq",
                "i64_lt_s",
            }:
                if len(stack) < 2:
                    return None
                b_v, a_v = _i64(stack.pop()), _i64(stack.pop())
                if tok == "i64_add":
                    stack.append(_i64(a_v + b_v))
                elif tok == "i64_sub":
                    stack.append(_i64(a_v - b_v))
                elif tok == "i64_mul":
                    stack.append(_i64(a_v * b_v))
                elif tok == "i64_and":
                    stack.append(_i64(a_v & b_v))
                elif tok == "i64_or":
                    stack.append(_i64(a_v | b_v))
                elif tok == "i64_xor":
                    stack.append(_i64(a_v ^ b_v))
                elif tok == "i64_eq":
                    stack.append(1 if a_v == b_v else 0)
                elif tok == "i64_lt_s":
                    stack.append(1 if a_v < b_v else 0)
            elif tok in {"f32_add", "f32_sub", "f32_mul", "f32_div", "f32_gt", "f32_lt"}:
                if len(stack) < 2:
                    return None
                b_v, a_v = float(stack.pop()), float(stack.pop())
                if tok == "f32_add":
                    stack.append(_f32(a_v + b_v))
                elif tok == "f32_sub":
                    stack.append(_f32(a_v - b_v))
                elif tok == "f32_mul":
                    stack.append(_f32(a_v * b_v))
                elif tok == "f32_div":
                    if b_v == 0.0:
                        return None
                    stack.append(_f32(a_v / b_v))
                elif tok == "f32_gt":
                    stack.append(1 if a_v > b_v else 0)
                elif tok == "f32_lt":
                    stack.append(1 if a_v < b_v else 0)
            else:
                return None
            pc += 1
        if not returned:
            ret_val = stack[-1] if stack else 0
        outputs.append(_norm_probe_out(ret_val, result_type))
        if has_memory:
            outputs.append(tuple(mem[:6]))
    return (int(sig_id), tuple(param_types), result_type, bool(has_memory), tuple(outputs))


def _symbolic_expr(tok_names: list[str], param_types: list[str]) -> tuple[str, list[str]]:
    """Symbolic stack evaluator extracting clean algebraic & control-flow summaries."""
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
            else:
                loop_ops.append(f"init local{idx} = {val}")
            continue
        if tok.startswith(("i32_const_", "i64_const_")):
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
            addr_name = "base" if addr == "x" else addr
            stack.append(f"mem_{ty}[{addr_name}+{off}]")
            mem_ops.append(f"load {ty} at {addr_name} + {off}")
            continue
        if tok.startswith(("i32_store_", "f32_store_")):
            off = tok.rsplit("_", 1)[1]
            ty = tok.split("_", 1)[0]
            val = stack.pop() if stack else "v"
            addr = stack.pop() if stack else "base"
            addr_name = "base" if addr == "x" else addr
            mem_ops.append(f"store {ty} {val} at {addr_name} + {off}")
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


def _describe_counted_loop(
    tok_names: list[str], param_types: list[str], rng: random.Random
) -> str | None:
    """Parse canonical counted loop patterns into varied natural-English descriptions."""
    if len(tok_names) < 12 or "loop_void" not in tok_names:
        return None
    lidx = tok_names.index("loop_void")
    if lidx < 2 or not tok_names[lidx - 2].startswith("i32_const_"):
        return None
    steps_s = tok_names[lidx - 2].rsplit("_", 1)[1]
    if not steps_s.isdigit():
        return None
    steps = int(steps_s)
    # Match loop body pattern after loop_void: [local_get_0, operand, op, local_set_0, ...]
    if lidx + 4 >= len(tok_names) or tok_names[lidx + 1] != "local_get_0":
        return None
    operand = tok_names[lidx + 2]
    op = tok_names[lidx + 3]
    if operand == "local_get_0" and op == "i32_add":
        return rng.choice(
            [
                f"Double x repeatedly in a {steps}-step loop (returns x * {1 << min(steps, 10)}).",
                f"Loop {steps} iterations doubling x each step returning x * {1 << min(steps, 10)}.",
                f"Iterate {steps} loop steps doubling x on every iteration.",
            ]
        )
    if operand == "local_get_1" and len(param_types) >= 2:
        if op == "i32_add":
            return rng.choice(
                [
                    f"Run a {steps}-iteration loop adding y to x each step (returns x + {steps} * y).",
                    f"Loop {steps} iterations adding y into accumulator x each step.",
                    f"Add y to x across {steps} counted loop iterations returning x + {steps} * y.",
                ]
            )
        if op == "i32_sub":
            return rng.choice(
                [
                    f"Run a {steps}-step loop subtracting y from x each iteration (returns x - {steps} * y).",
                    f"Loop {steps} iterations subtracting y from x on each step.",
                    f"Subtract y from x across {steps} loop iterations (returns x - {steps} * y).",
                ]
            )
        if op == "i32_shl":
            return rng.choice(
                [
                    f"Run a {steps}-step loop shifting x left by y on each iteration.",
                    f"Iterate {steps} loop steps shifting x left by y bits each time.",
                    f"Loop {steps} iterations computing x <<= y each step.",
                ]
            )
        if op == "i32_xor":
            return rng.choice(
                [
                    f"Iterate {steps} loop steps applying XOR y to x each iteration.",
                    f"Run a {steps}-step loop XORing y into x each step.",
                ]
            )
        if op == "i32_or":
            return rng.choice(
                [
                    f"Run a {steps}-step loop applying bitwise OR y to x each iteration.",
                    f"Loop {steps} iterations updating x = x | y.",
                ]
            )
    if operand.startswith("i32_const_"):
        cval = operand.rsplit("_", 1)[1]
        if op == "i32_add":
            tot = int(cval) * steps if cval.lstrip("-").isdigit() else None
            ret_note = f" (returns x + {tot})" if tot is not None else ""
            return rng.choice(
                [
                    f"Run a {steps}-step counted loop adding {cval} to x on each iteration{ret_note}.",
                    f"Loop {steps} iterations adding {cval} to x each step{ret_note}.",
                    f"Increment x by {cval} across {steps} loop iterations{ret_note}.",
                ]
            )
        if op == "i32_sub":
            tot = int(cval) * steps if cval.lstrip("-").isdigit() else None
            ret_note = f" (returns x - {tot})" if tot is not None else ""
            return rng.choice(
                [
                    f"Run a {steps}-iteration loop subtracting {cval} from x each step{ret_note}.",
                    f"Loop {steps} iterations subtracting {cval} from x{ret_note}.",
                    f"Subtract {cval} from x across {steps} counted loop steps{ret_note}.",
                ]
            )
        if op == "i32_xor":
            return rng.choice(
                [
                    f"Run a {steps}-step loop applying bitwise XOR {cval} to x each iteration.",
                    f"Loop {steps} iterations XORing {cval} with x.",
                ]
            )
        if op == "i32_or":
            return rng.choice(
                [
                    f"Run a {steps}-step loop applying bitwise OR {cval} to x each iteration.",
                    f"Iterate {steps} loop steps computing x | {cval}.",
                ]
            )
        if op == "i32_shl":
            return rng.choice(
                [
                    f"Shift x left by {cval} on each of {steps} loop iterations.",
                    f"Loop {steps} iterations shifting x left by {cval} bits.",
                ]
            )
    return None


def _describe_memory_pattern(tok_names: list[str], param_types: list[str]) -> str | None:
    """Emit crisp natural-English descriptions for common linear-memory access patterns."""
    if (
        len(tok_names) == 3
        and tok_names[0] == "local_get_0"
        and tok_names[1].startswith("i32_load_")
    ):
        off = tok_names[1].rsplit("_", 1)[1]
        return f"Load the 32-bit integer at linear memory byte address base + {off}."
    if (
        len(tok_names) == 3
        and tok_names[0] == "local_get_0"
        and tok_names[1].startswith("f32_load_")
    ):
        off = tok_names[1].rsplit("_", 1)[1]
        return f"Load the 32-bit f32 float at linear memory byte address base + {off}."
    if (
        len(tok_names) == 5
        and tok_names[0] == "local_get_0"
        and tok_names[1].startswith("i32_load_")
        and tok_names[2].startswith("i32_const_")
    ):
        off = tok_names[1].rsplit("_", 1)[1]
        cval = tok_names[2].rsplit("_", 1)[1]
        op = tok_names[3]
        if op == "i32_add":
            return f"Load i32 from memory at base + {off} and add {cval}."
        if op == "i32_sub":
            return f"Load i32 from memory at base + {off} and subtract {cval}."
        if op == "i32_mul":
            return f"Load i32 from memory at base + {off} and multiply by {cval}."
        if op == "i32_and":
            return f"Load i32 from memory at base + {off} and mask with & {cval}."
    if (
        len(tok_names) == 5
        and tok_names[0] == "local_get_0"
        and tok_names[1].startswith("i32_load_")
        and tok_names[2] == "local_get_1"
        and len(param_types) >= 2
    ):
        off = tok_names[1].rsplit("_", 1)[1]
        op = tok_names[3]
        verb = {"i32_add": "Add", "i32_sub": "Subtract", "i32_mul": "Multiply"}.get(op)
        if verb:
            return f"Load i32 at linear memory base + {off} and combine with second argument y ({verb})."
    if (
        len(tok_names) == 6
        and tok_names[1].startswith("i32_load_")
        and tok_names[3].startswith("i32_load_")
    ):
        a0 = "base" if tok_names[0] == "local_get_0" else "arg1"
        a1 = "base" if tok_names[2] == "local_get_0" else "arg1"
        o0 = tok_names[1].rsplit("_", 1)[1]
        o1 = tok_names[3].rsplit("_", 1)[1]
        op = tok_names[4]
        if op == "i32_add":
            return f"Load and sum the two i32 memory words at {a0} + {o0} and {a1} + {o1}."
        if op == "i32_sub":
            return f"Compute the difference of i32 memory words at {a0} + {o0} minus {a1} + {o1}."
        if op == "i32_mul":
            return f"Multiply loaded i32 words at {a0} + {o0} and {a1} + {o1}."
        if op == "i32_xor":
            return f"Compute bitwise XOR of i32 memory words at {a0} + {o0} and {a1} + {o1}."
    return None


def _english_subexpr(
    tok_names: list[str], param_types: list[str], rng: random.Random
) -> tuple[str, list[str]]:
    """Bottom-up semantic English verbalizer composable across multi-step sub-expressions."""
    pnames = ["x", "y", "z", "w"]
    stack: list[str] = []
    notes: list[str] = []
    in_loop = False
    for i, tok in enumerate(tok_names):
        if tok == "loop_void":
            in_loop = True
            notes.append("counted loop")
        elif tok == "block_void":
            notes.append("forward block")
        elif tok.startswith("if_"):
            cond_s = stack.pop() if stack else "condition"
            notes.append(f"if {cond_s}")
        elif tok in ("else", "end", "return", "drop", "br_if_0", "br_if_1", "br_if_2"):
            continue
        elif tok.startswith("local_get_"):
            idx = int(tok.rsplit("_", 1)[1])
            stack.append(pnames[idx] if idx < len(param_types) else f"tmp{idx}")
        elif tok.startswith("local_set_"):
            idx = int(tok.rsplit("_", 1)[1])
            val = stack.pop() if stack else "acc"
            notes.append(f"{'update' if in_loop else 'init'} local{idx} = {val}")
        elif tok.startswith(("i32_const_", "i64_const_")):
            stack.append(tok.rsplit("_", 1)[1])
        elif tok.startswith("f32_const_"):
            stack.append(f"{tok.rsplit('_', 1)[1]}.0")
        elif tok == "i64_extend_i32_s":
            a = stack.pop() if stack else "x"
            stack.append(
                rng.choice(
                    [
                        f"sign-extended 64-bit i64({a})",
                        f"widened i64({a})",
                        f"i64({a})",
                    ]
                )
            )
        elif tok == "i32_wrap_i64":
            a = stack.pop() if stack else "x"
            stack.append(rng.choice([f"32-bit wrapped {a}", f"i32({a})"]))
        elif tok == "f32_convert_i32_s":
            a = stack.pop() if stack else "x"
            stack.append(rng.choice([f"f32 float({a})", f"converted f32({a})"]))
        elif tok == "i32_trunc_f32_s":
            a = stack.pop() if stack else "x"
            stack.append(f"truncated i32({a})")
        elif tok == "i32_eqz":
            a = stack.pop() if stack else "x"
            stack.append(rng.choice([f"({a} == 0)", f"zero-test of {a}"]))
        elif tok == "f32_abs":
            a = stack.pop() if stack else "x"
            stack.append(
                rng.choice(
                    [
                        f"the absolute value |{a}|",
                        f"magnitude |{a}|",
                        f"floating-point abs({a})",
                    ]
                )
            )
        elif tok == "f32_neg":
            a = stack.pop() if stack else "x"
            stack.append(rng.choice([f"negated (-{a})", f"the negation -{a}"]))
        elif tok == "select":
            c = stack.pop() if stack else "cond"
            f_val = stack.pop() if stack else "0"
            t_val = stack.pop() if stack else "x"
            if f_val == "0" and ">" in c:
                stack.append(rng.choice([f"ReLU({t_val})", f"positive clamp of {t_val}"]))
            else:
                stack.append(f"({t_val} if {c} else {f_val})")
        elif tok.startswith(("i32_load_", "f32_load_")):
            off = tok.rsplit("_", 1)[1]
            ty = tok.split("_", 1)[0]
            addr = stack.pop() if stack else "base"
            addr_name = "base" if addr == "x" else ("arg1" if addr == "y" else addr)
            stack.append(
                rng.choice(
                    [
                        f"{ty} word at linear memory {addr_name} + {off}",
                        f"{ty} loaded from {addr_name} + {off}",
                    ]
                )
            )
            notes.append(f"load {ty} from {addr_name} + {off}")
        elif tok.startswith(("i32_store_", "f32_store_")):
            off = tok.rsplit("_", 1)[1]
            ty = tok.split("_", 1)[0]
            val = stack.pop() if stack else "v"
            addr = stack.pop() if stack else "base"
            addr_name = "base" if addr == "x" else addr
            notes.append(f"store {ty} {val} at linear memory {addr_name} + {off}")
        else:
            b = stack.pop() if stack else "y"
            a = stack.pop() if stack else "x"
            if tok in ("i32_add", "i64_add", "f32_add"):
                if a == b and len(a) <= 12:
                    stack.append(
                        rng.choice([f"double {a} ({a} + {a})", f"twice {a}", f"({a} + {a})"])
                    )
                else:
                    stack.append(rng.choice([f"({a} + {b})", f"the sum of {a} and {b}"]))
            elif tok in ("i32_sub", "i64_sub", "f32_sub"):
                stack.append(rng.choice([f"({a} - {b})", f"({a} minus {b})"]))
            elif tok in ("i32_mul", "i64_mul", "f32_mul"):
                if a == b and len(a) <= 12:
                    stack.append(
                        rng.choice([f"the square {a} * {a}", f"squared {a}", f"({a} * {a})"])
                    )
                else:
                    stack.append(rng.choice([f"({a} * {b})", f"product of {a} and {b}"]))
            elif tok in ("i32_and", "i64_and"):
                if b == "1":
                    stack.append(rng.choice([f"the low parity bit ({a} & 1)", f"({a} & 1)"]))
                else:
                    stack.append(rng.choice([f"bitwise AND ({a} & {b})", f"({a} & {b})"]))
            elif tok in ("i32_or", "i64_or"):
                stack.append(f"bitwise OR ({a} | {b})")
            elif tok in ("i32_xor", "i64_xor"):
                stack.append(rng.choice([f"bitwise XOR ({a} ^ {b})", f"({a} ^ {b})"]))
            elif tok == "i32_shl":
                stack.append(rng.choice([f"{a} shifted left by {b} bits", f"({a} << {b})"]))
            elif tok == "i32_shr_u":
                stack.append(f"logical right shift ({a} >>> {b})")
            elif tok == "i32_shr_s":
                stack.append(f"arithmetic right shift ({a} >> {b})")
            elif tok in ("i32_gt_s", "i32_gt_u", "f32_gt"):
                stack.append(f"({a} > {b})")
            elif tok in ("i32_lt_s", "i32_lt_u", "i64_lt_s", "f32_lt"):
                stack.append(f"({a} < {b})")
            elif tok in ("i32_eq", "i64_eq"):
                stack.append(f"({a} == {b})")
            elif tok == "f32_div":
                stack.append(f"({a} / {b})")
            else:
                stack.append(f"{tok}({a}, {b})")
        _ = i
    res_s = stack[-1] if stack else "0"
    if len(res_s) > 84:
        res_s = res_s[:81] + "..."
    return res_s, notes


def verbalize_program(
    cat: str,
    tok_names: list[str],
    param_types: list[str],
    result_type: str,
    has_memory: bool,
    rng: random.Random,
    hint_name: str | None = None,
) -> str:
    """Synthesize diverse natural-language descriptions without opening-prefix shortcuts."""
    expr, notes = _symbolic_expr(tok_names, param_types)
    en_expr, en_notes = _english_subexpr(tok_names, param_types, rng)
    sig_str = f"({', '.join(param_types)}) -> {result_type}"
    pnames = ["x", "y", "z", "w"][: len(param_types)]
    args_str = ", ".join(f"{n}: {t}" for n, t in zip(pnames, param_types))

    if hint_name:
        clean_name = hint_name.replace("_", " ")
        return rng.choice(
            [
                f"Implement `{clean_name}` with signature {sig_str}: {expr}.",
                f"Return {en_expr} for `{clean_name}` ({sig_str}).",
                f"Calculate {en_expr} in {result_type} for `{clean_name}`.",
            ]
        )

    style = rng.randint(0, 15)
    english_hints: list[str] = []

    if cat == "loop_i32":
        ld = _describe_counted_loop(tok_names, param_types, rng)
        if ld is not None:
            return f"Counted i32 loop ({sig_str}): {ld}" if rng.random() < 0.25 else ld

    if cat == "memory_i32" or has_memory:
        md = _describe_memory_pattern(tok_names, param_types)
        if md:
            english_hints.append(md)
        if any("store " in n for n in notes) and len(tok_names) >= 7:
            store_note = next((n for n in notes if n.startswith("store ")), "")
            if store_note:
                english_hints.append(
                    f"{store_note.capitalize()} in linear memory and return {en_expr}."
                )

    # Single-op unary constants
    if len(tok_names) == 4 and tok_names[0] == "local_get_0" and tok_names[-1] == "return":
        op_t = tok_names[2]
        c_tok = tok_names[1]
        if c_tok.startswith("i32_const_"):
            cv = c_tok.rsplit("_", 1)[1]
            map32 = {
                "i32_add": f"Add {cv} to signed 32-bit integer x returning x + {cv}.",
                "i32_sub": f"Subtract {cv} from signed 32-bit integer x returning x - {cv}.",
                "i32_mul": f"Multiply signed 32-bit integer x by {cv} and return i32.",
                "i32_and": f"Compute bitwise AND of 32-bit integer x with mask {cv}.",
                "i32_or": f"Compute bitwise OR of 32-bit integer x with {cv}.",
                "i32_xor": f"Compute bitwise XOR of 32-bit integer x with {cv}.",
                "i32_shl": f"Shift 32-bit integer x left by {cv} bits.",
                "i32_shr_u": f"Logical right shift 32-bit integer x by {cv} bits.",
            }
            if op_t in map32:
                english_hints.append(map32[op_t])
        elif c_tok.startswith("i64_const_"):
            cv = c_tok.rsplit("_", 1)[1]
            map64 = {
                "i64_add": f"Add {cv} to 64-bit signed integer x returning i64.",
                "i64_sub": f"Subtract {cv} from 64-bit integer x returning i64.",
                "i64_mul": f"Multiply 64-bit integer x by {cv} returning i64.",
                "i64_and": f"Mask 64-bit integer x with bitwise AND {cv} returning x & {cv}.",
                "i64_or": f"Bitwise OR 64-bit integer x with {cv}.",
                "i64_xor": f"Bitwise XOR 64-bit integer x with {cv}.",
            }
            if op_t in map64:
                english_hints.append(map64[op_t])
        elif c_tok.startswith("f32_const_"):
            cv = f"{c_tok.rsplit('_', 1)[1]}.0"
            mapf = {
                "f32_add": f"Add {cv} to floating-point f32 input x.",
                "f32_sub": f"Subtract {cv} from f32 floating-point input x.",
                "f32_mul": f"Multiply f32 floating-point value x by {cv}.",
                "f32_div": f"Divide f32 floating-point value x by {cv}.",
            }
            if op_t in mapf:
                english_hints.append(mapf[op_t])

    # Binary widening i32 -> i64
    if (
        len(tok_names) >= 6
        and tok_names[1] == "i64_extend_i32_s"
        and len(param_types) == 2
        and param_types[0] == "i32"
        and result_type == "i64"
    ):
        english_hints.append(
            f"Sign-extend i32 arguments x and y to 64-bit i64 and return {en_expr}."
        )
        english_hints.append(f"Widen 32-bit inputs ({args_str}) to i64 returning {expr}.")

    # Binary 4-token patterns
    if tok_names[:2] == ["local_get_0", "local_get_1"] and len(tok_names) == 4:
        op_t = tok_names[2]
        ty_w = op_t.split("_")[0]
        if op_t in ("i32_add", "i64_add", "f32_add"):
            english_hints.append(f"Add {ty_w} inputs x and y returning x + y.")
            english_hints.append(f"Return the {ty_w} sum x + y of two arguments.")
        elif op_t in ("i32_sub", "i64_sub", "f32_sub"):
            english_hints.append(f"Subtract {ty_w} argument y from x returning x - y.")
        elif op_t in ("i32_mul", "i64_mul", "f32_mul"):
            english_hints.append(f"Multiply two {ty_w} arguments x and y returning x * y.")
        elif op_t in ("i32_xor", "i64_xor"):
            english_hints.append(f"Compute bitwise XOR of two {ty_w} integers x and y.")
        elif op_t in ("i32_and", "i64_and"):
            english_hints.append(f"Compute bitwise AND x & y of two {ty_w} integers.")
        elif op_t in ("i32_or", "i64_or"):
            english_hints.append(f"Compute bitwise OR x | y of two {ty_w} integers.")

    # Imperative semantic hints on typed_f32 & typed_i64 so opening verbs never become category shortcuts
    if cat == "typed_f32":
        if "f32_abs" in tok_names:
            english_hints.append(
                f"Return the floating-point absolute magnitude {en_expr} for f32 input(s) ({args_str})."
            )
        if "f32_neg" in tok_names:
            english_hints.append(
                f"Negate floating-point f32 value(s) computing {en_expr} -> {result_type}."
            )
        english_hints.extend(
            [
                f"Add or combine f32 floats ({args_str}): {en_expr} returning {result_type}."
                if "f32_add" in tok_names
                else f"Transform f32 float input(s) ({args_str}) returning {en_expr}.",
                f"Return IEEE f32 float result {en_expr} for ({args_str}).",
                f"Calculate {en_expr} in floating-point f32 arithmetic.",
            ]
        )
    elif cat == "typed_i64":
        widen_note = "widening i32 to " if "i64_extend_i32_s" in tok_names else ""
        english_hints.extend(
            [
                f"Return 64-bit i64 value {en_expr} {widen_note}for ({args_str}).",
                f"Calculate {widen_note}64-bit integer {en_expr} as i64.",
                f"Apply 64-bit i64 operation {en_expr} on ({args_str}).",
            ]
        )

    if english_hints and rng.random() < 0.55:
        return rng.choice(english_hints)

    if cat == "i32_core":
        if expr == "(x * x)":
            return rng.choice(
                [
                    "Compute the square x * x of signed 32-bit integer x.",
                    "Square 32-bit input x returning i32.",
                ]
            )
        if expr == "(x + x)":
            return rng.choice(
                [
                    "Double x (x + x) as a signed 32-bit integer.",
                    "Add 32-bit integer x to itself.",
                ]
            )
        templates = [
            f"Return {en_expr} as {result_type} for 32-bit integer inputs ({args_str}).",
            f"Compute {en_expr} for i32 inputs ({args_str}) returning {result_type}.",
            f"Evaluate 32-bit integer expression {expr} ({sig_str}).",
            f"Calculate {result_type} result {expr} from signed i32 ({args_str}).",
            f"Given ({args_str}), return 32-bit i32 value {en_expr}.",
            f"Transform i32 inputs ({args_str}) into {en_expr} ({result_type}).",
        ]
        return templates[style % len(templates)]

    if cat == "typed_i64":
        widen_note = "sign-extending i32 inputs to i64 " if "i64_extend_i32_s" in tok_names else ""
        templates = [
            f"Return 64-bit integer {result_type} {en_expr} {widen_note}for ({args_str}).",
            f"Compute {en_expr} {widen_note}returning 64-bit i64 ({sig_str}).",
            f"Evaluate 64-bit i64 expression {expr} {widen_note}for ({args_str}).",
            f"Calculate {widen_note}64-bit i64 value {expr} from ({args_str}).",
            f"Given ({args_str}), return 64-bit {result_type} {en_expr}.",
            f"Transform ({args_str}) into {widen_note}i64 output {en_expr}.",
        ]
        return templates[style % len(templates)]

    if cat == "typed_f32":
        templates = [
            f"Return floating-point {result_type} {en_expr} for f32 ({args_str}).",
            f"Compute IEEE f32 float {en_expr} for ({args_str}) returning {result_type}.",
            f"Evaluate floating-point f32 expression {expr} ({sig_str}).",
            f"Calculate f32 float result {expr} from ({args_str}).",
            f"Given f32 inputs ({args_str}), return {en_expr} as {result_type}.",
            f"Transform floating-point f32 ({args_str}) into {en_expr}.",
        ]
        return templates[style % len(templates)]

    if cat == "memory_i32":
        mem_summary = "; ".join(n for n in en_notes if "load" in n or "store" in n)[:90]
        if not mem_summary:
            mem_summary = "linear memory load/store"
        templates = [
            f"Return {en_expr} as {result_type} from linear memory ({mem_summary}).",
            f"Compute linear memory {result_type} kernel ({mem_summary}): {expr}.",
            f"Evaluate memory access ({mem_summary}) returning {en_expr} ({sig_str}).",
            f"Given linear memory ({mem_summary}), return {expr} as {result_type}.",
            f"Transform linear memory words ({mem_summary}) into {en_expr}.",
        ]
        return templates[style % len(templates)]

    # loop_i32 fallback (preserve both loop counter init and body updates!)
    loop_summary = (
        "; ".join(n for n in en_notes if "init" in n or "update" in n)[:96] or "counted loop over x"
    )
    templates = [
        f"Return {en_expr} after counted i32 loop ({loop_summary}) for ({args_str}).",
        f"Compute counted loop ({loop_summary}) for ({args_str}) returning {en_expr}.",
        f"Evaluate bounded loop ({loop_summary}) in i32 -> {expr}.",
        f"Given ({args_str}), run counted loop ({loop_summary}) returning {expr}.",
    ]
    return templates[style % len(templates)]


def _generate_compositional_curriculum(rng: random.Random) -> list[dict[str, Any]]:
    """Build rich, non-leaking compositional typed programs spanning all 5 categories."""
    programs: list[dict[str, Any]] = []
    seen_items: set[tuple[str, tuple[str, ...], tuple[str, ...], str, bool]] = set()
    mem_words = [10, 20, 30, 40, 50, 60]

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
        dedup_k = (cat, tuple(params), tuple(toks), result, has_mem)
        if dedup_k in seen_items:
            return
        seen_items.add(dedup_k)

        two_ptr = len(params) >= 2 and any(
            idx > 0 and toks[idx - 1] == "local_get_1" and "_load_" in toks[idx]
            for idx in range(len(toks))
        )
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
        for idx, vals in enumerate(sample_inputs):
            a = vals[: len(params)]
            if params[0] == "f32":
                a = [_f32(float(v) * 0.5) for v in a]
            if has_mem:
                mem_hex = "0a000000140000001e00000028000000320000003c000000"
                a[0] = (idx % 2) * 4
                if two_ptr:
                    a[1] = 8 if idx % 2 == 0 else 4
                out_v = eval_fn(*a)
                targs = [{"type": ty, "value": int(v)} for ty, v in zip(params, a)]
                exp_val = (
                    _f32(out_v)
                    if result == "f32"
                    else (_i64(out_v) if result == "i64" else _i32(out_v))
                )
                cases.append(
                    {
                        "args": targs,
                        "expect": {"type": result, "value": exp_val},
                        "memory_hex": mem_hex,
                    }
                )
            else:
                out_v = eval_fn(*a)
                exp_val = (
                    _f32(out_v)
                    if result == "f32"
                    else (_i64(out_v) if result == "i64" else _i32(out_v))
                )
                cases.append(
                    {
                        "args": [{"type": ty, "value": v} for ty, v in zip(params, a)],
                        "expect": {"type": result, "value": exp_val},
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

    i32_bin_ops: list[tuple[str, Any]] = [
        ("i32_add", lambda x, y: _i32(int(x) + int(y))),
        ("i32_sub", lambda x, y: _i32(int(x) - int(y))),
        ("i32_mul", lambda x, y: _i32(int(x) * int(y))),
        ("i32_and", lambda x, y: _i32(int(x) & int(y))),
        ("i32_or", lambda x, y: _i32(int(x) | int(y))),
        ("i32_xor", lambda x, y: _i32(int(x) ^ int(y))),
    ]

    # --- 1. i32_core: single-op, 2-step, double/square/parity/shift/ReLU compositions ---
    for c in (0, 1, 2, 4, 8, 16, -1):
        ctok = f"i32_const_{c}"
        for op_n, fn in i32_bin_ops:
            add_item(
                "i32_core",
                ["i32"],
                "i32",
                [],
                False,
                ["local_get_0", ctok, op_n, "return"],
                lambda x, k=c, f=fn: f(x, k),
            )
        if 0 <= c < 16:
            add_item(
                "i32_core",
                ["i32"],
                "i32",
                [],
                False,
                ["local_get_0", ctok, "i32_shl", "return"],
                lambda x, k=c: _i32(int(x) << (k & 31)),
            )

    for a in (1, 2, 4, 8, 16):
        for b in (1, 2, 4):
            add_item(
                "i32_core",
                ["i32"],
                "i32",
                [],
                False,
                ["local_get_0", f"i32_const_{a}", "i32_add", f"i32_const_{b}", "i32_add", "return"],
                lambda x, k1=a, k2=b: _i32(int(x) + k1 + k2),
            )
            add_item(
                "i32_core",
                ["i32"],
                "i32",
                [],
                False,
                ["local_get_0", f"i32_const_{a}", f"i32_const_{b}", "i32_sub", "i32_and", "return"],
                lambda x, k1=a, k2=b: _i32(int(x) & (k1 - k2)),
            )
    for c in (1, 2, 4, 8):
        for op_n, fn in [*i32_bin_ops[:3], ("i32_xor", i32_bin_ops[5][1])]:
            # Compound (x + x) op c and (x * x) op c
            add_item(
                "i32_core",
                ["i32"],
                "i32",
                [],
                False,
                ["local_get_0", "local_get_0", "i32_add", f"i32_const_{c}", op_n, "return"],
                lambda x, k=c, f=fn: f(int(x) + int(x), k),
            )
            add_item(
                "i32_core",
                ["i32"],
                "i32",
                [],
                False,
                ["local_get_0", "local_get_0", "i32_mul", f"i32_const_{c}", op_n, "return"],
                lambda x, k=c, f=fn: f(int(x) * int(x), k),
            )
            # ReLU(x) op c and ReLU(x op c)
            if op_n in ("i32_add", "i32_sub", "i32_xor"):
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
                        f"i32_const_{c}",
                        op_n,
                        "return",
                    ],
                    lambda x, k=c, f=fn: f(int(x) if int(x) > 0 else 0, k),
                )
        for op_p, fn_p in [("i32_add", i32_bin_ops[0][1]), ("i32_xor", i32_bin_ops[5][1])]:
            add_item(
                "i32_core",
                ["i32"],
                "i32",
                [],
                False,
                ["local_get_0", "i32_const_1", "i32_and", f"i32_const_{c}", op_p, "return"],
                lambda x, k=c, f=fn_p: f(int(x) & 1, k),
            )
            add_item(
                "i32_core",
                ["i32"],
                "i32",
                [],
                False,
                ["local_get_0", f"i32_const_{c}", op_p, "i32_const_1", "i32_and", "return"],
                lambda x, k=c, f=fn_p: f(int(x), k) & 1,
            )
    for s in (1, 2, 4):
        for c in (1, 2, 4):
            for op_s, fn_s in [
                ("i32_add", i32_bin_ops[0][1]),
                ("i32_sub", i32_bin_ops[1][1]),
                ("i32_xor", i32_bin_ops[5][1]),
            ]:
                add_item(
                    "i32_core",
                    ["i32"],
                    "i32",
                    [],
                    False,
                    ["local_get_0", f"i32_const_{s}", "i32_shl", f"i32_const_{c}", op_s, "return"],
                    lambda x, sh=s, k=c, f=fn_s: f(_i32(int(x) << sh), k),
                )
    for op_n, fn in i32_bin_ops:
        add_item(
            "i32_core",
            ["i32", "i32"],
            "i32",
            [],
            False,
            ["local_get_0", "local_get_1", op_n, "return"],
            fn,
        )
        if op_n in ("i32_add", "i32_sub", "i32_xor"):
            add_item(
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                False,
                ["local_get_0", "local_get_0", "i32_add", "local_get_1", op_n, "return"],
                lambda x, y, f=fn: f(int(x) + int(x), y),
            )
            add_item(
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                False,
                ["local_get_0", "local_get_0", "i32_mul", "local_get_1", op_n, "return"],
                lambda x, y, f=fn: f(int(x) * int(x), y),
            )
        for c in (1, 2, 4):
            add_item(
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                False,
                ["local_get_0", "local_get_1", op_n, f"i32_const_{c}", "i32_add", "return"],
                lambda x, y, f=fn, k=c: _i32(f(x, y) + k),
            )
    for s in (1, 2):
        for op_n, fn in i32_bin_ops[:2]:
            add_item(
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                False,
                ["local_get_0", "local_get_1", op_n, f"i32_const_{s}", "i32_shl", "return"],
                lambda x, y, f=fn, sh=s: _i32(f(x, y) << sh),
            )
    add_item(
        "i32_core",
        ["i32", "i32"],
        "i32",
        [],
        False,
        [
            "local_get_0",
            "local_get_1",
            "local_get_0",
            "local_get_1",
            "i32_gt_s",
            "select",
            "return",
        ],
        lambda x, y: int(x) if int(x) > int(y) else int(y),
    )
    add_item(
        "i32_core",
        ["i32", "i32"],
        "i32",
        [],
        False,
        [
            "local_get_0",
            "local_get_1",
            "local_get_0",
            "local_get_1",
            "i32_lt_s",
            "select",
            "return",
        ],
        lambda x, y: int(x) if int(x) < int(y) else int(y),
    )
    add_item("i32_core", ["i32"], "i32", [], False, ["local_get_0", "return"], lambda x: _i32(x))
    add_item(
        "i32_core",
        ["i32"],
        "i32",
        [],
        False,
        ["local_get_0", "local_get_0", "i32_add", "return"],
        lambda x: _i32(int(x) + int(x)),
    )
    add_item(
        "i32_core",
        ["i32"],
        "i32",
        [],
        False,
        ["local_get_0", "local_get_0", "i32_mul", "return"],
        lambda x: _i32(int(x) * int(x)),
    )

    # --- 2. typed_i64: rich direct i64 + widened i32->i64 + compound compositions ---
    i64_ops: list[tuple[str, Any]] = [
        ("i64_add", lambda x, y: _i64(int(x) + int(y))),
        ("i64_sub", lambda x, y: _i64(int(x) - int(y))),
        ("i64_mul", lambda x, y: _i64(int(x) * int(y))),
        ("i64_and", lambda x, y: _i64(int(x) & int(y))),
        ("i64_or", lambda x, y: _i64(int(x) | int(y))),
        ("i64_xor", lambda x, y: _i64(int(x) ^ int(y))),
    ]
    for op_n, fn in i64_ops:
        add_item(
            "typed_i64",
            ["i64", "i64"],
            "i64",
            [],
            False,
            ["local_get_0", "local_get_1", op_n, "return"],
            fn,
        )
        add_item(
            "typed_i64",
            ["i32", "i32"],
            "i64",
            [],
            False,
            ["local_get_0", "i64_extend_i32_s", "local_get_1", "i64_extend_i32_s", op_n, "return"],
            fn,
        )
        for op2, fn2 in [*i64_ops[:3], ("i64_xor", i64_ops[5][1])]:
            for c in (0, 1):
                add_item(
                    "typed_i64",
                    ["i64", "i64"],
                    "i64",
                    [],
                    False,
                    ["local_get_0", "local_get_1", op_n, f"i64_const_{c}", op2, "return"],
                    lambda x, y, f1=fn, f2=fn2, k=c: f2(f1(x, y), k),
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
                    op_n,
                    "i64_const_1",
                    op2,
                    "return",
                ],
                lambda x, y, f1=fn, f2=fn2: f2(f1(x, y), 1),
            )
            add_item(
                "typed_i64",
                ["i64", "i64"],
                "i64",
                [],
                False,
                ["local_get_0", "local_get_1", op_n, "local_get_0", op2, "return"],
                lambda x, y, f1=fn, f2=fn2: f2(f1(x, y), x),
            )
        # Double & square + op2 in i64 (both i64 and widened i32->i64)
        if op_n in ("i64_add", "i64_sub", "i64_xor", "i64_mul"):
            add_item(
                "typed_i64",
                ["i64"],
                "i64",
                [],
                False,
                ["local_get_0", "local_get_0", "i64_add", "i64_const_1", op_n, "return"],
                lambda x, f=fn: f(_i64(int(x) + int(x)), 1),
            )
            add_item(
                "typed_i64",
                ["i64"],
                "i64",
                [],
                False,
                ["local_get_0", "local_get_0", "i64_mul", "i64_const_1", op_n, "return"],
                lambda x, f=fn: f(_i64(int(x) * int(x)), 1),
            )
            add_item(
                "typed_i64",
                ["i64", "i64"],
                "i64",
                [],
                False,
                ["local_get_0", "local_get_0", "i64_add", "local_get_1", op_n, "return"],
                lambda x, y, f=fn: f(_i64(int(x) + int(x)), y),
            )
            add_item(
                "typed_i64",
                ["i64", "i64"],
                "i64",
                [],
                False,
                ["local_get_0", "local_get_0", "i64_mul", "local_get_1", op_n, "return"],
                lambda x, y, f=fn: f(_i64(int(x) * int(x)), y),
            )
            add_item(
                "typed_i64",
                ["i64"],
                "i64",
                [],
                False,
                ["local_get_0", "i64_const_1", op_n, "i64_const_1", "i64_and", "return"],
                lambda x, f=fn: _i64(f(int(x), 1) & 1),
            )
            add_item(
                "typed_i64",
                ["i64"],
                "i64",
                [],
                False,
                ["local_get_0", "i64_const_1", "i64_and", "i64_const_1", op_n, "return"],
                lambda x, f=fn: f(int(x) & 1, 1),
            )
            add_item(
                "typed_i64",
                ["i32"],
                "i64",
                [],
                False,
                ["local_get_0", "i64_extend_i32_s", "i64_const_1", op_n, "return"],
                lambda x, f=fn: f(int(x), 1),
            )
            add_item(
                "typed_i64",
                ["i32"],
                "i64",
                [],
                False,
                [
                    "local_get_0",
                    "i64_extend_i32_s",
                    "local_get_0",
                    "i64_extend_i32_s",
                    op_n,
                    "return",
                ],
                lambda x, f=fn: f(int(x), int(x)),
            )
    for op1, fn1 in i64_ops:
        for op2, fn2 in i64_ops[:4]:
            add_item(
                "typed_i64",
                ["i64"],
                "i64",
                [],
                False,
                ["local_get_0", "i64_const_1", op1, "i64_const_1", op2, "return"],
                lambda x, f1=fn1, f2=fn2: f2(f1(x, 1), 1),
            )
            add_item(
                "typed_i64",
                ["i64"],
                "i64",
                [],
                False,
                ["local_get_0", "i64_const_1", op1, "local_get_0", op2, "return"],
                lambda x, f1=fn1, f2=fn2: f2(f1(x, 1), x),
            )
    add_item(
        "typed_i64",
        ["i64"],
        "i64",
        [],
        False,
        ["local_get_0", "i64_const_1", "i64_add", "return"],
        lambda x: _i64(int(x) + 1),
    )
    add_item(
        "typed_i64",
        ["i64"],
        "i64",
        [],
        False,
        ["local_get_0", "i64_const_1", "i64_sub", "return"],
        lambda x: _i64(int(x) - 1),
    )
    add_item(
        "typed_i64",
        ["i64"],
        "i64",
        [],
        False,
        ["local_get_0", "local_get_0", "i64_add", "return"],
        lambda x: _i64(int(x) + int(x)),
    )
    add_item(
        "typed_i64",
        ["i64"],
        "i64",
        [],
        False,
        ["local_get_0", "local_get_0", "i64_mul", "return"],
        lambda x: _i64(int(x) * int(x)),
    )

    # --- 3. typed_f32: rich abs / neg / double / square / 2-step / convert compositions ---
    f32_ops: list[tuple[str, Any]] = [
        ("f32_add", lambda x, y: _f32(float(x) + float(y))),
        ("f32_sub", lambda x, y: _f32(float(x) - float(y))),
        ("f32_mul", lambda x, y: _f32(float(x) * float(y))),
    ]
    for op1, fn1 in f32_ops:
        add_item(
            "typed_f32",
            ["f32", "f32"],
            "f32",
            [],
            False,
            ["local_get_0", "local_get_1", op1, "return"],
            fn1,
        )
        # |x op y|, -(x op y), (-x) op y, |x| op y, |x| op |y|
        add_item(
            "typed_f32",
            ["f32", "f32"],
            "f32",
            [],
            False,
            ["local_get_0", "local_get_1", op1, "f32_abs", "return"],
            lambda x, y, f=fn1: _f32(abs(f(x, y))),
        )
        add_item(
            "typed_f32",
            ["f32", "f32"],
            "f32",
            [],
            False,
            ["local_get_0", "local_get_1", op1, "f32_neg", "return"],
            lambda x, y, f=fn1: _f32(-f(x, y)),
        )
        add_item(
            "typed_f32",
            ["f32", "f32"],
            "f32",
            [],
            False,
            ["local_get_0", "f32_abs", "local_get_1", op1, "return"],
            lambda x, y, f=fn1: f(abs(float(x)), y),
        )
        add_item(
            "typed_f32",
            ["f32", "f32"],
            "f32",
            [],
            False,
            ["local_get_0", "f32_neg", "local_get_1", op1, "return"],
            lambda x, y, f=fn1: f(-float(x), y),
        )
        add_item(
            "typed_f32",
            ["f32", "f32"],
            "f32",
            [],
            False,
            ["local_get_0", "f32_abs", "local_get_1", "f32_abs", op1, "return"],
            lambda x, y, f=fn1: f(abs(float(x)), abs(float(y))),
        )
        # Unary abs/neg + constant
        for c in (0, 1):
            ctok = f"f32_const_{c}"
            add_item(
                "typed_f32",
                ["f32"],
                "f32",
                [],
                False,
                ["local_get_0", "f32_abs", ctok, op1, "return"],
                lambda x, k=float(c), f=fn1: f(abs(float(x)), k),
            )
            add_item(
                "typed_f32",
                ["f32"],
                "f32",
                [],
                False,
                ["local_get_0", "f32_neg", ctok, op1, "return"],
                lambda x, k=float(c), f=fn1: f(-float(x), k),
            )
            add_item(
                "typed_f32",
                ["f32"],
                "f32",
                [],
                False,
                ["local_get_0", ctok, op1, "f32_abs", "return"],
                lambda x, k=float(c), f=fn1: _f32(abs(f(x, k))),
            )
            add_item(
                "typed_f32",
                ["f32"],
                "f32",
                [],
                False,
                ["local_get_0", ctok, op1, "f32_neg", "return"],
                lambda x, k=float(c), f=fn1: _f32(-f(x, k)),
            )
        # Double & square + op1 (unary + c, unary + x, binary + y)
        add_item(
            "typed_f32",
            ["f32"],
            "f32",
            [],
            False,
            ["local_get_0", "local_get_0", "f32_add", "f32_const_1", op1, "return"],
            lambda x, f=fn1: f(_f32(float(x) + float(x)), 1.0),
        )
        add_item(
            "typed_f32",
            ["f32"],
            "f32",
            [],
            False,
            ["local_get_0", "local_get_0", "f32_mul", "f32_const_1", op1, "return"],
            lambda x, f=fn1: f(_f32(float(x) * float(x)), 1.0),
        )
        add_item(
            "typed_f32",
            ["f32"],
            "f32",
            [],
            False,
            ["local_get_0", "local_get_0", "f32_mul", "local_get_0", op1, "return"],
            lambda x, f=fn1: f(_f32(float(x) * float(x)), x),
        )
        add_item(
            "typed_f32",
            ["f32", "f32"],
            "f32",
            [],
            False,
            ["local_get_0", "local_get_0", "f32_add", "local_get_1", op1, "return"],
            lambda x, y, f=fn1: f(_f32(float(x) + float(x)), y),
        )
        add_item(
            "typed_f32",
            ["f32", "f32"],
            "f32",
            [],
            False,
            ["local_get_0", "local_get_0", "f32_mul", "local_get_1", op1, "return"],
            lambda x, y, f=fn1: f(_f32(float(x) * float(x)), y),
        )
        for op2, fn2 in f32_ops:
            add_item(
                "typed_f32",
                ["f32", "f32"],
                "f32",
                [],
                False,
                ["local_get_0", "local_get_1", op1, "f32_const_1", op2, "return"],
                lambda x, y, f1=fn1, f2=fn2: f2(f1(x, y), 1.0),
            )
            add_item(
                "typed_f32",
                ["f32", "f32"],
                "f32",
                [],
                False,
                ["local_get_0", "f32_const_1", op1, "local_get_1", op2, "return"],
                lambda x, y, f1=fn1, f2=fn2: f2(f1(x, 1.0), y),
            )
            add_item(
                "typed_f32",
                ["f32", "f32"],
                "f32",
                [],
                False,
                ["local_get_0", "local_get_1", op1, "local_get_0", op2, "return"],
                lambda x, y, f1=fn1, f2=fn2: f2(f1(x, y), x),
            )
            add_item(
                "typed_f32",
                ["f32"],
                "f32",
                [],
                False,
                ["local_get_0", "f32_const_1", op1, "f32_const_1", op2, "return"],
                lambda x, f1=fn1, f2=fn2: f2(f1(x, 1.0), 1.0),
            )
            add_item(
                "typed_f32",
                ["f32"],
                "f32",
                [],
                False,
                ["local_get_0", "f32_const_1", op1, "local_get_0", op2, "return"],
                lambda x, f1=fn1, f2=fn2: f2(f1(x, 1.0), x),
            )
    add_item(
        "typed_f32",
        ["f32"],
        "f32",
        [],
        False,
        ["local_get_0", "f32_neg", "f32_abs", "return"],
        lambda x: _f32(abs(-float(x))),
    )
    add_item(
        "typed_f32",
        ["f32"],
        "f32",
        [],
        False,
        ["local_get_0", "f32_abs", "f32_neg", "return"],
        lambda x: _f32(-abs(float(x))),
    )
    add_item(
        "typed_f32",
        ["f32"],
        "f32",
        [],
        False,
        ["local_get_0", "f32_const_0", "local_get_0", "f32_const_0", "f32_gt", "select", "return"],
        lambda x: _f32(float(x) if float(x) > 0.0 else 0.0),
    )
    add_item(
        "typed_f32",
        ["f32", "f32"],
        "f32",
        [],
        False,
        ["local_get_0", "local_get_1", "local_get_0", "local_get_1", "f32_gt", "select", "return"],
        lambda x, y: _f32(float(x) if float(x) > float(y) else float(y)),
    )

    # --- 4. memory_i32: single/dual offsets, 2nd arg, two-pointer loads, store-then-reload ---
    for off in (0, 4, 8, 12):
        w_off = off // 4
        add_item(
            "memory_i32",
            ["i32"],
            "i32",
            [],
            True,
            ["local_get_0", f"i32_load_{off}", "return"],
            lambda a, wo=w_off: mem_words[(a // 4) + wo],
        )
        for c in (1, 2, 4, 8):
            for op_m, fn_m in i32_bin_ops:
                add_item(
                    "memory_i32",
                    ["i32"],
                    "i32",
                    [],
                    True,
                    ["local_get_0", f"i32_load_{off}", f"i32_const_{c}", op_m, "return"],
                    lambda a, wo=w_off, k=c, f=fn_m: f(mem_words[(a // 4) + wo], k),
                )
        for op_m, fn_m in i32_bin_ops:
            add_item(
                "memory_i32",
                ["i32", "i32"],
                "i32",
                [],
                True,
                ["local_get_0", f"i32_load_{off}", "local_get_1", op_m, "return"],
                lambda a, b, wo=w_off, f=fn_m: f(mem_words[(a // 4) + wo], b),
            )
    for o0, o1 in ((0, 4), (0, 8), (0, 12), (4, 8), (4, 12), (8, 12)):
        w0, w1 = o0 // 4, o1 // 4
        for op_m, fn_m in i32_bin_ops:
            add_item(
                "memory_i32",
                ["i32"],
                "i32",
                [],
                True,
                ["local_get_0", f"i32_load_{o0}", "local_get_0", f"i32_load_{o1}", op_m, "return"],
                lambda a, k0=w0, k1=w1, f=fn_m: f(
                    mem_words[(a // 4) + k0], mem_words[(a // 4) + k1]
                ),
            )
    for o0, o1 in ((0, 0), (0, 4), (4, 0), (4, 4)):
        w0, w1 = o0 // 4, o1 // 4
        for op_m, fn_m in [*i32_bin_ops[:3], ("i32_xor", i32_bin_ops[5][1])]:
            add_item(
                "memory_i32",
                ["i32", "i32"],
                "i32",
                [],
                True,
                ["local_get_0", f"i32_load_{o0}", "local_get_1", f"i32_load_{o1}", op_m, "return"],
                lambda a, b, k0=w0, k1=w1, f=fn_m: f(
                    mem_words[(a // 4) + k0], mem_words[(b // 4) + k1]
                ),
            )
    for off in (0, 4, 8):
        for c in (1, 2, 4):
            for op_m, fn_m in [
                ("i32_add", i32_bin_ops[0][1]),
                ("i32_sub", i32_bin_ops[1][1]),
                ("i32_xor", i32_bin_ops[5][1]),
            ]:
                add_item(
                    "memory_i32",
                    ["i32", "i32"],
                    "i32",
                    [],
                    True,
                    [
                        "local_get_0",
                        "local_get_1",
                        f"i32_store_{off}",
                        "local_get_0",
                        f"i32_load_{off}",
                        f"i32_const_{c}",
                        op_m,
                        "return",
                    ],
                    lambda a, b, k=c, f=fn_m: f(b, k),
                )

    # --- 5. loop_i32: counted loops with varied ops, deltas, and 2-arg accumulators ---
    def _run_loop(x: int, y_or_d: int, s: int, op_n: str) -> int:
        acc = _i32(x)
        rhs = _i32(y_or_d)
        sh = _u32(rhs) & 31
        for _ in range(s):
            if op_n == "i32_add":
                acc = _i32(acc + rhs)
            elif op_n == "i32_sub":
                acc = _i32(acc - rhs)
            elif op_n == "i32_xor":
                acc = _i32(acc ^ rhs)
            elif op_n == "i32_or":
                acc = _i32(acc | rhs)
            elif op_n == "i32_shl":
                acc = _i32(acc << sh)
            elif op_n == "double":
                acc = _i32(acc + acc)
        return acc

    for steps in (1, 2, 4, 8):
        for delta in (1, 2, 4, 8):
            for op_l in ("i32_add", "i32_sub", "i32_xor", "i32_or"):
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
                        op_l,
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
                    lambda x, s=steps, d=delta, o=op_l: _run_loop(x, d, s, o),
                )
        for sh in (1, 2):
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
                    f"i32_const_{sh}",
                    "i32_shl",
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
                lambda x, s=steps, d=sh: _run_loop(x, d, s, "i32_shl"),
            )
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
                "local_get_0",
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
            lambda x, s=steps: _run_loop(x, 0, s, "double"),
        )
        for op_l in ("i32_add", "i32_sub", "i32_xor", "i32_or", "i32_shl"):
            add_item(
                "loop_i32",
                ["i32", "i32"],
                "i32",
                ["i32"],
                False,
                [
                    f"i32_const_{steps}",
                    "local_set_2",
                    "loop_void",
                    "local_get_0",
                    "local_get_1",
                    op_l,
                    "local_set_0",
                    "local_get_2",
                    "i32_const_1",
                    "i32_sub",
                    "local_set_2",
                    "local_get_2",
                    "i32_const_0",
                    "i32_gt_s",
                    "br_if_0",
                    "end",
                    "local_get_0",
                    "return",
                ],
                lambda x, y, s=steps, o=op_l: _run_loop(x, y, s, o),
            )

    rng.shuffle(programs)
    return programs


def _load_exclusion_sets() -> tuple[set[str], set[tuple[str, ...]], set[str], set[tuple[Any, ...]]]:
    digests: set[str] = set()
    token_tuples: set[tuple[str, ...]] = set()
    prompts: set[str] = set()
    beh_sigs: set[tuple[Any, ...]] = set()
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
                rtoks = [str(x) for x in t["ref_tokens"]]
                token_tuples.add(tuple(rtoks))
                if "param_types" in t and "result_type" in t and "sig_id" in t:
                    bsig = _eval_tokens_probe_signature(
                        rtoks,
                        list(t["param_types"]),
                        str(t["result_type"]),
                        t.get("memory_pages") is not None,
                        int(t["sig_id"]),
                    )
                    if bsig is not None:
                        beh_sigs.add(bsig)
            if t.get("prompt"):
                prompts.add(str(t["prompt"]).strip().lower())
    return digests, token_tuples, prompts, beh_sigs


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


def _load_training_pools(
    corpus_dir: Path, max_corpus_per_cat: int = 5000
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], int]:
    """Return `(corpus_by_cat, comp_by_cat, filtered_leaks)` with 4-layer strict anti-leakage."""
    excl_digests, excl_tokens, excl_prompts, excl_beh_sigs = _load_exclusion_sets()
    rng = random.Random(2026)
    corpus_by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    comp_by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    beh_to_id: dict[tuple[int, str], int] = {}
    filtered = 0

    def get_beh_id(sid: int, dig: str) -> int:
        key = (sid, dig)
        if key not in beh_to_id:
            beh_to_id[key] = len(beh_to_id)
        return beh_to_id[key]

    for sp in sorted(corpus_dir.glob("typed_shard_*.jsonl")):
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                cat = str(r.get("category", ""))
                if cat not in corpus_by_cat:
                    continue
                toks = list(r.get("typed_token_names") or [])
                if not toks or not all(t in TYPED_NAME_TO_ID for t in toks):
                    continue
                # Filter degenerate constant-return filler carrying no input-dependent semantics
                if len(toks) <= 2 and "_const_" in toks[0]:
                    continue
                tok_tuple = tuple(toks)
                cases = list(r.get("cases") or [])
                if not cases:
                    continue
                sid = CAT_TO_SIG[cat]
                dig = _canonical_behavior_digest(sid, cases)
                has_mem = r.get("memory_pages") is not None or any(
                    bool(c.get("memory_hex")) for c in cases
                )
                bsig = _eval_tokens_probe_signature(
                    toks, list(r["param_types"]), str(r["result_type"]), has_mem, sid
                )
                if (
                    dig in excl_digests
                    or tok_tuple in excl_tokens
                    or (bsig is not None and bsig in excl_beh_sigs)
                ):
                    filtered += 1
                    continue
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
                assert dig not in excl_digests and tok_tuple not in excl_tokens
                corpus_by_cat[cat].append(
                    {
                        "category": cat,
                        "sig_id": sid,
                        "beh_id": get_beh_id(sid, dig),
                        "digest": dig,
                        "prompt": prompt,
                        "hint_name": None,
                        "tok_names": toks,
                        "param_types": list(r["param_types"]),
                        "result_type": str(r["result_type"]),
                        "has_memory": has_mem,
                        "ids": [TYPED_NAME_TO_ID[t] for t in toks],
                        "feats": feats,
                        "mask": mask,
                    }
                )

    # Add non-heldout Rust kernels into clean compositional pool
    lk_path = ROOT / "benchmarks" / "typed_kernels" / "lifted_kernels.json"
    if lk_path.is_file():
        lk = json.loads(lk_path.read_text(encoding="utf-8"))
        for k in lk.get("kernels", []):
            name = str(k["name"])
            if _kernel_is_heldout(name):
                continue
            cat = str(k.get("category", ""))
            if cat not in comp_by_cat:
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
            has_mem = bool(k.get("has_memory"))
            bsig = _eval_tokens_probe_signature(
                toks_k, list(k["param_types"]), str(k["result_type"]), has_mem, sid
            )
            if (
                dig in excl_digests
                or tuple(toks_k) in excl_tokens
                or (bsig is not None and bsig in excl_beh_sigs)
            ):
                filtered += 1
                continue
            has_locs = bool(mod["func"].get("locals")) or bool(k.get("has_locals"))
            feats, mask = encode_typed_pairs_v2_np(
                len(k["param_types"]),
                k["result_type"],
                cases_k,
                has_memory=has_mem,
                has_locals=has_locs,
            )
            pr = verbalize_program(
                cat,
                toks_k,
                list(k["param_types"]),
                str(k["result_type"]),
                has_mem,
                rng,
                hint_name=name,
            )
            assert dig not in excl_digests and tuple(toks_k) not in excl_tokens
            comp_by_cat[cat].append(
                {
                    "category": cat,
                    "sig_id": sid,
                    "beh_id": get_beh_id(sid, dig),
                    "digest": dig,
                    "prompt": pr,
                    "hint_name": name,
                    "tok_names": toks_k,
                    "param_types": list(k["param_types"]),
                    "result_type": str(k["result_type"]),
                    "has_memory": has_mem,
                    "ids": ids_k,
                    "feats": feats,
                    "mask": mask,
                }
            )

    # Add expanded compositional curriculum (strictly checked against 4-layer exclusion sets)
    for cur in _generate_compositional_curriculum(rng):
        tok_tuple = tuple(cur["tok_names"])
        cat = cur["category"]
        sid = CAT_TO_SIG[cat]
        dig = _canonical_behavior_digest(sid, cur["cases"])
        has_mem = cur["memory_pages"] is not None
        bsig = _eval_tokens_probe_signature(
            cur["tok_names"], cur["param_types"], cur["result_type"], has_mem, sid
        )
        if (
            tok_tuple in excl_tokens
            or dig in excl_digests
            or (bsig is not None and bsig in excl_beh_sigs)
        ):
            filtered += 1
            continue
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
            filtered += 1
            continue
        assert dig not in excl_digests and tok_tuple not in excl_tokens
        comp_by_cat[cat].append(
            {
                "category": cat,
                "sig_id": sid,
                "beh_id": get_beh_id(sid, dig),
                "digest": dig,
                "prompt": pr,
                "hint_name": None,
                "tok_names": cur["tok_names"],
                "param_types": cur["param_types"],
                "result_type": cur["result_type"],
                "has_memory": has_mem,
                "ids": [TYPED_NAME_TO_ID[t] for t in cur["tok_names"]],
                "feats": feats,
                "mask": mask,
            }
        )

    # Code2Skill (`arXiv:2609.05571`) colliding-prompt pre-filter:
    # drop ambiguous corpus prompts that map to >=2 distinct behavioral IDs.
    prompt_behs: dict[str, set[int]] = {}
    for cat in CATEGORIES:
        for row in corpus_by_cat[cat]:
            pkey = str(row["prompt"]).strip().lower()
            prompt_behs.setdefault(pkey, set()).add(int(row["beh_id"]))
    ambig_prompts = {p for p, bset in prompt_behs.items() if len(bset) >= 2}
    ambig_dropped = 0
    for cat in CATEGORIES:
        kept = [
            r for r in corpus_by_cat[cat] if str(r["prompt"]).strip().lower() not in ambig_prompts
        ]
        if len(kept) >= max(128, len(corpus_by_cat[cat]) // 4):
            ambig_dropped += len(corpus_by_cat[cat]) - len(kept)
            corpus_by_cat[cat] = kept
        rng.shuffle(corpus_by_cat[cat])
        corpus_by_cat[cat] = corpus_by_cat[cat][:max_corpus_per_cat]
        rng.shuffle(comp_by_cat[cat])
    if ambig_dropped > 0:
        print(f"Code2Skill prompt pre-filter dropped {ambig_dropped} colliding corpus rows.")
    return corpus_by_cat, comp_by_cat, filtered


def _multi_pos_infonce(sim_mat: mx.array, pos_mask: mx.array) -> mx.array:
    """Symmetric multi-positive InfoNCE avoiding false negatives across equivalent behaviors."""
    pos_counts = mx.maximum(mx.sum(pos_mask, axis=-1), 1.0)
    row_lse = mx.logsumexp(sim_mat, axis=-1, keepdims=True)
    row_ce = -mx.sum(pos_mask * (sim_mat - row_lse), axis=-1) / pos_counts
    col_lse = mx.logsumexp(sim_mat.T, axis=-1, keepdims=True)
    col_ce = -mx.sum(pos_mask.T * (sim_mat.T - col_lse), axis=-1) / pos_counts
    return 0.5 * (mx.mean(row_ce) + mx.mean(col_ce))


def evaluate_grounding_metrics(
    bridge: PromptLatentBridgeMLX,
    rows: list[dict[str, Any]],
    enc: Any,
    dec: Any,
    part_mask_row: mx.array,
) -> dict[str, Any]:
    """Evaluate semantic alignment (`arXiv:2612.26993` Table 2 metrics + within-cat retrieval)."""
    if not rows:
        return {}
    z_nls: list[np.ndarray] = []
    z_tgts: list[np.ndarray] = []
    sigs: list[int] = []
    behs: list[int] = []
    tok_hits = 0
    tok_tot = 0
    sig_hits = 0

    for vs in range(0, len(rows), 128):
        vb = rows[vs : vs + 128]
        v_arr, v_idx = encode_prompt_bytes_batch([x["prompt"] for x in vb])
        feats = np.stack([x["feats"] for x in vb], axis=0)
        mask = np.stack([x["mask"] for x in vb], axis=0)
        v_sigs = np.asarray([x["sig_id"] for x in vb], dtype=np.int32)
        vz_tgt, _ = enc.encode_with_parts(mx.array(feats), mx.array(mask), mx.array(v_sigs))
        vz_nl, vp_nl, vsig_lg = bridge(mx.array(v_arr), mx.array(v_idx))
        mx.eval(vz_tgt, vz_nl, vp_nl, vsig_lg)

        z_nls.append(np.asarray(vz_nl.tolist(), dtype=np.float32))
        z_tgts.append(np.asarray(vz_tgt.tolist(), dtype=np.float32))
        sigs.extend(int(x["sig_id"]) for x in vb)
        behs.extend(int(x["beh_id"]) for x in vb)
        preds_sig = np.asarray(mx.argmax(vsig_lg, axis=-1).tolist(), dtype=np.int32)
        sig_hits += int(np.sum(preds_sig == v_sigs))

        max_len = max(len(x["ids"]) for x in vb)
        inp = np.full((len(vb), max_len), TYPED_PAD_ID, dtype=np.int32)
        tgt = np.full((len(vb), max_len), TYPED_PAD_ID, dtype=np.int32)
        for i, x in enumerate(vb):
            ids = x["ids"]
            inp[i, 0] = TYPED_BOS_ID
            if len(ids) > 1:
                inp[i, 1 : len(ids)] = ids[:-1]
            tgt[i, : len(ids)] = ids
        vp_pad = mx.concatenate([vp_nl, mx.zeros((len(vb), 8 - BRIDGE_NUM_PARTS, Z_DIM))], axis=1)
        v_pmask = mx.repeat(part_mask_row, len(vb), axis=0)
        v_lg = dec.forward_logits(
            vz_nl, mx.array(v_sigs), mx.array(inp), parts=vp_pad, part_mask=v_pmask
        )
        v_preds = np.asarray(mx.argmax(v_lg, axis=-1).tolist(), dtype=np.int32)
        valid = tgt != TYPED_PAD_ID
        tok_hits += int(np.sum((v_preds == tgt) & valid))
        tok_tot += int(np.sum(valid))

    zn_all = np.concatenate(z_nls, axis=0)
    zt_all = np.concatenate(z_tgts, axis=0)
    zn_norm = zn_all / (np.linalg.norm(zn_all, axis=-1, keepdims=True) + 1e-8)
    zt_norm = zt_all / (np.linalg.norm(zt_all, axis=-1, keepdims=True) + 1e-8)
    cos_mean = float(np.mean(np.sum(zn_norm * zt_norm, axis=-1)))
    l2_dists = np.linalg.norm(zn_all - zt_all, axis=-1)
    l2_mean = float(np.mean(l2_dists))

    # Random permutation baseline L2 within each category
    rng_perm = np.random.default_rng(7)
    perm_idx = np.arange(len(zt_all))
    sigs_arr = np.asarray(sigs)
    behs_arr = np.asarray(behs)
    for sid in np.unique(sigs_arr):
        idxs = np.where(sigs_arr == sid)[0]
        shuffled = idxs.copy()
        rng_perm.shuffle(shuffled)
        perm_idx[idxs] = shuffled
    rand_l2_mean = float(np.mean(np.linalg.norm(zn_all - zt_all[perm_idx], axis=-1)))
    delta_l2_pct = ((l2_mean - rand_l2_mean) / max(rand_l2_mean, 1e-8)) * 100.0

    # Within-category retrieval@1 / @5 against unique behavioral prototypes
    top1_hits = 0
    top5_hits = 0
    ret_total = 0
    for sid in np.unique(sigs_arr):
        idxs = np.where(sigs_arr == sid)[0]
        if len(idxs) < 2:
            continue
        proto_vecs: list[np.ndarray] = []
        proto_behs: list[int] = []
        seen_b: set[int] = set()
        for idx in idxs:
            b = int(behs_arr[idx])
            if b not in seen_b:
                seen_b.add(b)
                proto_vecs.append(zt_norm[idx])
                proto_behs.append(b)
        if len(proto_behs) < 2:
            continue
        p_mat = np.stack(proto_vecs, axis=0)
        p_behs = np.asarray(proto_behs)
        q_mat = zn_norm[idxs]
        sims = q_mat @ p_mat.T
        order = np.argsort(-sims, axis=-1)
        for q_i, true_idx in enumerate(idxs):
            true_b = behs_arr[true_idx]
            ranked_behs = p_behs[order[q_i]]
            if ranked_behs[0] == true_b:
                top1_hits += 1
            if true_b in ranked_behs[:5]:
                top5_hits += 1
            ret_total += 1

    return {
        "n": len(rows),
        "val_token_acc": round(tok_hits / max(tok_tot, 1), 4),
        "val_sig_acc": round(sig_hits / max(len(rows), 1), 4),
        "mean_cosine_to_z_beh": round(cos_mean, 4),
        "mean_l2_to_z_beh": round(l2_mean, 4),
        "random_baseline_l2": round(rand_l2_mean, 4),
        "delta_l2_vs_random_pct": round(delta_l2_pct, 2),
        "within_category_retrieval_top1": round(top1_hits / max(ret_total, 1), 4),
        "within_category_retrieval_top5": round(top5_hits / max(ret_total, 1), 4),
    }


def _rows_from_prompt_latent_bench(enc: Any) -> list[dict[str, Any]]:
    suite_p = ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json"
    if not suite_p.is_file():
        return []
    suite = json.loads(suite_p.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for idx, t in enumerate(suite.get("zero_shot_tasks", [])):
        cases = list(t.get("hidden_cases") or [])
        if not cases:
            continue
        has_mem = t.get("memory_pages") is not None
        has_locs = bool(t.get("locals"))
        feats, mask = encode_typed_pairs_v2_np(
            len(t["param_types"]),
            t["result_type"],
            cases,
            has_memory=has_mem,
            has_locals=has_locs,
        )
        toks = list(t.get("ref_tokens") or [])
        if not all(n in TYPED_NAME_TO_ID for n in toks):
            continue
        rows.append(
            {
                "sig_id": int(t["sig_id"]),
                "beh_id": 1_000_000 + idx,
                "prompt": str(t["prompt"]),
                "ids": [TYPED_NAME_TO_ID[n] for n in toks],
                "feats": feats,
                "mask": mask,
            }
        )
    return rows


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
        for s_idx, (cat, text) in enumerate(prompts):
            b_arr, l_idx = encode_prompt_bytes_batch([text])
            z_whole, parts, sig_logits = bridge(mx.array(b_arr), mx.array(l_idx))
            mx.eval(z_whole, parts, sig_logits)
            sl = [round(float(v), 7) for v in sig_logits[0].tolist()]
            pred_sid = int(max(range(len(sl)), key=lambda i: sl[i]))
            entry: dict[str, Any] = {
                "category": cat,
                "prompt": text,
                "predicted_sig_id": pred_sid,
                "sig_logits": sl,
                "z_whole": [round(float(v), 7) for v in z_whole[0].tolist()],
                "parts": [[round(float(v), 7) for v in row] for row in parts[0].tolist()],
            }
            if bridge.remory is not None:
                ctx_z_io = [round(0.35 * math.sin(0.7 * i + 0.3 * s_idx), 6) for i in range(Z_DIM)]
                _, ctx_parts, _ = bridge(
                    mx.array(b_arr),
                    mx.array(l_idx),
                    z_cond=mx.array([ctx_z_io], dtype=mx.float32),
                )
                mx.eval(ctx_parts)
                entry["context_z_io"] = ctx_z_io
                entry["context_parts"] = [
                    [round(float(v), 7) for v in row] for row in ctx_parts[0].tolist()
                ]
            samples.append(entry)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"schema_version": 1, "arch": BRIDGE_ARCH, "samples": samples}, indent=2) + "\n",
        encoding="utf-8",
    )


def _train_bridge_loop(
    *,
    train_corpus: dict[str, list[dict[str, Any]]],
    train_comp: dict[str, list[dict[str, Any]]],
    val_rows: list[dict[str, Any]],
    bench_rows: list[dict[str, Any]],
    enc: Any,
    dec: Any,
    epochs: int,
    batch_size: int,
    lr: float,
    save_path: Path | None,
    snapshot_epoch: int | None = None,
    refresh_prompts: bool = True,
    tag_name: str = "Bridge",
) -> tuple[PromptLatentBridgeMLX, dict[str, Any] | None, dict[str, Any]]:
    mx.random.seed(1337 if refresh_prompts else 9001)
    bridge = PromptLatentBridgeMLX()
    mx.eval(bridge.parameters())

    n_per_cat = 1600
    steps_per_epoch = max(1, (n_per_cat * len(CATEGORIES)) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, min(steps_per_epoch * 2, total_steps // 10))
    lr_sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.05, lr, warmup_steps),
            optim.cosine_decay(lr, max(1, total_steps - warmup_steps), end=lr * 0.05),
        ],
        [warmup_steps],
    )
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.02)

    part_mask_row = mx.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)[None, :]
    part_mask_fixed = mx.repeat(part_mask_row, batch_size, axis=0)
    rng = random.Random(1337 if refresh_prompts else 9001)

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
        z_io_sim: mx.array,
        sig_ids: mx.array,
        beh_ids: mx.array,
        inp_toks: mx.array,
        tgt_toks: mx.array,
    ) -> mx.array:
        h, z_nl, base_parts, sig_logits = model.encode_hidden(byte_arr, last_idx, training=True)
        parts_nl = (
            model.remory(h, last_idx, z_nl, base_parts) if model.remory is not None else base_parts
        )
        l_mse = mx.mean((z_nl - z_tgt) ** 2)
        zn = z_nl / (mx.sqrt(mx.sum(z_nl * z_nl, axis=-1, keepdims=True)) + 1e-6)
        zt = z_tgt / (mx.sqrt(mx.sum(z_tgt * z_tgt, axis=-1, keepdims=True)) + 1e-6)
        l_cos = 1.0 - mx.mean(mx.sum(zn * zt, axis=-1))

        sim_mat = (zn @ zt.T) / 0.07
        pos_mask = (beh_ids[:, None] == beh_ids[None, :]).astype(mx.float32)
        l_nce_multi = _multi_pos_infonce(sim_mat, pos_mask)

        # Within-category hard-negative behavioral InfoNCE (`arXiv:2612.26993`)
        same_sig_mask = sig_ids[:, None] == sig_ids[None, :]
        masked_sim = mx.where(same_sig_mask, sim_mat, -1e9)
        l_nce_within = _multi_pos_infonce(masked_sim, pos_mask)

        # Multi-part CAFT prefix MSE + cosine alignment
        l_parts_mse = mx.mean((parts_nl - parts_tgt) ** 2)
        pn = parts_nl / (mx.sqrt(mx.sum(parts_nl * parts_nl, axis=-1, keepdims=True)) + 1e-6)
        pt = parts_tgt / (mx.sqrt(mx.sum(parts_tgt * parts_tgt, axis=-1, keepdims=True)) + 1e-6)
        l_parts_cos = 1.0 - mx.mean(mx.sum(pn * pt, axis=-1))

        l_sig = mx.mean(nn.losses.cross_entropy(sig_logits, sig_ids))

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

        parts_tgt_pad = mx.concatenate(
            [parts_tgt, mx.zeros((b_cur, 8 - BRIDGE_NUM_PARTS, Z_DIM))], axis=1
        )
        t_logits = mx.stop_gradient(
            dec.forward_logits(z_tgt, sig_ids, inp_toks, parts=parts_tgt_pad, part_mask=pmask)
        )
        tau = 2.0
        t_prob = mx.softmax(t_logits / tau, axis=-1)
        t_logp = mx.log(mx.maximum(t_prob, 1e-8))
        s_logp = (logits / tau) - mx.logsumexp(logits / tau, axis=-1, keepdims=True)
        kl_tok = mx.sum(t_prob * (t_logp - s_logp), axis=-1) * (tau * tau)
        l_kl = mx.sum(kl_tok * valid) / mx.maximum(mx.sum(valid), 1.0)

        l_remory = mx.array(0.0, dtype=mx.float32)
        if model.remory is not None:
            parts_rem = model.remory(h, last_idx, z_io_sim, base_parts)
            l_rem_mse = mx.mean((parts_rem - parts_tgt) ** 2)
            pr_n = parts_rem / (
                mx.sqrt(mx.sum(parts_rem * parts_rem, axis=-1, keepdims=True)) + 1e-6
            )
            l_rem_cos = 1.0 - mx.mean(mx.sum(pr_n * pt, axis=-1))
            sub = slice(None, None, 3)
            b_sub = int(byte_arr[sub].shape[0])
            parts_rem_pad = mx.concatenate(
                [parts_rem[sub], mx.zeros((b_sub, 8 - BRIDGE_NUM_PARTS, Z_DIM))], axis=1
            )
            logits_rem = dec.forward_logits(
                mx.stop_gradient(z_nl[sub]),
                sig_ids[sub],
                inp_toks[sub],
                parts=parts_rem_pad,
                part_mask=part_mask_fixed[:b_sub],
            )
            ce_rem = nn.losses.cross_entropy(
                logits_rem.reshape(-1, logits_rem.shape[-1]),
                tgt_toks[sub].reshape(-1),
                reduction="none",
            ).reshape(tgt_toks[sub].shape)
            valid_sub = valid[sub]
            l_rem_dec = mx.sum(ce_rem * valid_sub) / mx.maximum(mx.sum(valid_sub), 1.0)
            l_remory = 0.25 * (l_rem_dec + 0.5 * l_rem_mse + 0.5 * l_rem_cos)

        return (
            2.0 * l_dec
            + 0.5 * l_kl
            + 0.5 * l_mse
            + 0.75 * l_cos
            + 0.6 * l_nce_multi
            + 0.8 * l_nce_within
            + 0.3 * l_parts_mse
            + 0.3 * l_parts_cos
            + 0.8 * l_sig
            + l_remory
        )

    val_and_grad = nn.value_and_grad(bridge, loss_fn)
    best_val = -1.0
    snapshot_metrics: dict[str, Any] | None = None

    for epoch in range(1, epochs + 1):
        epoch_rows: list[dict[str, Any]] = []
        for cat in CATEGORIES:
            c_pool = train_comp[cat]
            r_pool = train_corpus[cat]
            n_comp_draw = min(int(n_per_cat * 0.35), len(c_pool) * 6) if c_pool else 0
            n_corp_draw = n_per_cat - n_comp_draw
            if n_comp_draw > 0:
                epoch_rows.extend(rng.choices(c_pool, k=n_comp_draw))
            if len(r_pool) >= n_corp_draw:
                epoch_rows.extend(rng.sample(r_pool, n_corp_draw))
            elif r_pool:
                epoch_rows.extend(rng.choices(r_pool, k=n_corp_draw))
        rng.shuffle(epoch_rows)

        tot_loss = 0.0
        n_batches = 0
        for s in range(0, len(epoch_rows), batch_size):
            batch = epoch_rows[s : s + batch_size]
            if len(batch) < 8:
                continue
            if refresh_prompts:
                prompts = [
                    x["prompt"]
                    if (epoch == 1 and rng.random() < 0.5)
                    else verbalize_program(
                        x["category"],
                        x["tok_names"],
                        x["param_types"],
                        x["result_type"],
                        x["has_memory"],
                        rng,
                        hint_name=x.get("hint_name"),
                    )
                    for x in batch
                ]
            else:
                prompts = [x["prompt"] for x in batch]

            b_arr, l_idx = encode_prompt_bytes_batch(prompts)
            z_tgt, parts_tgt = _compute_teacher(batch)
            # REMORY training context: ~1/3 clean I/O behavior proxy vs noisy I/O summary.
            use_noisy_io = (n_batches % 3) != 0
            if use_noisy_io:
                noise_np = (
                    np.random.default_rng(epoch * 100_003 + s)
                    .normal(0.0, 0.40, size=z_tgt.shape)
                    .astype(np.float32)
                )
                z_io_sim = mx.stop_gradient(z_tgt + mx.array(noise_np))
            else:
                z_io_sim = mx.stop_gradient(z_tgt)
            sigs = mx.array(np.asarray([x["sig_id"] for x in batch], dtype=np.int32))
            behs = mx.array(np.asarray([x["beh_id"] for x in batch], dtype=np.int32))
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
                z_io_sim,
                sigs,
                behs,
                mx.array(inp),
                mx.array(tgt),
            )
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(bridge, grads)
            mx.eval(bridge.parameters(), opt.state, loss)
            tot_loss += float(loss.item())
            n_batches += 1

        avg_loss = tot_loss / max(n_batches, 1)
        if snapshot_epoch is not None and epoch == snapshot_epoch:
            m_val = evaluate_grounding_metrics(bridge, val_rows, enc, dec, part_mask_row)
            m_bench = (
                evaluate_grounding_metrics(bridge, bench_rows, enc, dec, part_mask_row)
                if bench_rows
                else {}
            )
            snapshot_metrics = {"epoch": epoch, "val": m_val, "prompt_latent_bench": m_bench}

        if epoch % 2 == 0 or epoch == epochs:
            m = evaluate_grounding_metrics(bridge, val_rows, enc, dec, part_mask_row)
            score = (
                m["val_token_acc"]
                + 0.35 * m["mean_cosine_to_z_beh"]
                + 0.35 * m["within_category_retrieval_top1"]
                + 0.25 * m["val_sig_acc"]
            )
            tag = ""
            if save_path is not None and score > best_val:
                best_val = score
                save_bridge_safetensors(bridge, save_path)
                tag = " [best]"
            print(
                f"{tag_name} epoch {epoch:2d}/{epochs}: loss={avg_loss:.4f} "
                f"tok={m['val_token_acc']:.4f} sig={m['val_sig_acc']:.4f} "
                f"cos={m['mean_cosine_to_z_beh']:.4f} wc_top1={m['within_category_retrieval_top1']:.4f}{tag}"
            )
        else:
            print(f"{tag_name} epoch {epoch:2d}/{epochs}: loss={avg_loss:.4f}")

        if refresh_prompts and epoch == 6:
            pruned_counts: dict[str, int] = {}
            for cat in CATEGORIES:
                r_pool = train_corpus[cat]
                if len(r_pool) < 2000:
                    pruned_counts[cat] = 0
                    continue
                row_losses: list[float] = []
                for ps in range(0, len(r_pool), 256):
                    pbatch = r_pool[ps : ps + 256]
                    pb, pl = encode_prompt_bytes_batch([x["prompt"] for x in pbatch])
                    pz_nl, pparts_nl, _ = bridge(mx.array(pb), mx.array(pl), training=False)
                    psigs = mx.array(np.asarray([x["sig_id"] for x in pbatch], dtype=np.int32))
                    pmax = max(len(x["ids"]) for x in pbatch)
                    pinp = np.full((len(pbatch), pmax), TYPED_PAD_ID, dtype=np.int32)
                    ptgt = np.full((len(pbatch), pmax), TYPED_PAD_ID, dtype=np.int32)
                    for pi, px in enumerate(pbatch):
                        pids = px["ids"]
                        pinp[pi, 0] = TYPED_BOS_ID
                        if len(pids) > 1:
                            pinp[pi, 1 : len(pids)] = pids[:-1]
                        ptgt[pi, : len(pids)] = pids
                    pp_pad = mx.concatenate(
                        [pparts_nl, mx.zeros((len(pbatch), 8 - BRIDGE_NUM_PARTS, Z_DIM))], axis=1
                    )
                    ppmask = mx.repeat(part_mask_row, len(pbatch), axis=0)
                    plogits = dec.forward_logits(
                        pz_nl, psigs, mx.array(pinp), parts=pp_pad, part_mask=ppmask
                    )
                    ptgt_mx = mx.array(ptgt)
                    pvalid = (ptgt_mx != TYPED_PAD_ID).astype(mx.float32)
                    pce = nn.losses.cross_entropy(
                        plogits.reshape(-1, plogits.shape[-1]),
                        ptgt_mx.reshape(-1),
                        reduction="none",
                    ).reshape(ptgt_mx.shape)
                    row_ce = mx.sum(pce * pvalid, axis=1) / mx.maximum(mx.sum(pvalid, axis=1), 1.0)
                    mx.eval(row_ce)
                    row_losses.extend(float(v) for v in row_ce.tolist())
                arr = np.asarray(row_losses, dtype=np.float32)
                thresh = float(np.mean(arr) + 2.0 * np.std(arr))
                outliers = [i for i, v in enumerate(row_losses) if v > thresh]
                outliers.sort(key=lambda i: row_losses[i], reverse=True)
                max_drop = max(1, int(len(r_pool) * 0.05))
                drop_idx = set(outliers[:max_drop])
                new_pool = [r_pool[i] for i in range(len(r_pool)) if i not in drop_idx]
                pruned_counts[cat] = len(r_pool) - len(new_pool)
                train_corpus[cat] = new_pool
            print(
                f"{tag_name} code2skill_pruned={pruned_counts} total={sum(pruned_counts.values())}"
            )

    eval_bridge = (
        load_bridge_model(save_path) if save_path is not None and save_path.is_file() else bridge
    )
    final_metrics = {
        "epoch": epochs,
        "val": evaluate_grounding_metrics(eval_bridge, val_rows, enc, dec, part_mask_row),
        "prompt_latent_bench": (
            evaluate_grounding_metrics(eval_bridge, bench_rows, enc, dec, part_mask_row)
            if bench_rows
            else {}
        ),
    }
    return eval_bridge, snapshot_metrics, final_metrics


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
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--max-per-cat", type=int, default=5000)
    parser.add_argument("--run-scrambled-control", action="store_true")
    parser.add_argument("--control-epochs", type=int, default=12)
    parser.add_argument(
        "--control-out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "nl_bridge_grounding_control_v1.json",
    )
    parser.add_argument("--emit-parity-only", action="store_true")
    args = parser.parse_args()

    if args.emit_parity_only:
        bridge = load_bridge_model(args.out)
        emit_parity_fixture(bridge, args.parity_out)
        manifest = update_model_manifest(ROOT)
        print(f"Emitted parity -> {args.parity_out} and manifest -> {manifest}")
        return

    t0 = time.perf_counter()
    enc, dec = load_typed_models(args.enc, args.dec)
    mx.eval(enc.parameters(), dec.parameters())

    corpus_by_cat, comp_by_cat, filtered = _load_training_pools(
        args.corpus_dir, max_corpus_per_cat=args.max_per_cat
    )
    print(
        f"Loaded bridge pools (filtered_bench_leaks={filtered}): "
        f"corpus={ {c: len(corpus_by_cat[c]) for c in CATEGORIES} }, "
        f"compositional={ {c: len(comp_by_cat[c]) for c in CATEGORIES} }"
    )

    # Balanced held-out validation split from both compositional & corpus pools
    train_corpus: dict[str, list[dict[str, Any]]] = {}
    train_comp: dict[str, list[dict[str, Any]]] = {}
    val_rows: list[dict[str, Any]] = []
    for c in CATEGORIES:
        cp_items = comp_by_cat[c]
        cr_items = corpus_by_cat[c]
        n_v_cp = max(4, len(cp_items) // 10) if len(cp_items) > 10 else 0
        n_v_cr = max(32, len(cr_items) // 25)
        val_rows.extend(cp_items[:n_v_cp])
        val_rows.extend(cr_items[:n_v_cr])
        train_comp[c] = cp_items[n_v_cp:]
        train_corpus[c] = cr_items[n_v_cr:]

    bench_rows = _rows_from_prompt_latent_bench(enc)

    snap_ep = args.control_epochs if args.run_scrambled_control else None
    best_bridge, real_matched, real_final = _train_bridge_loop(
        train_corpus=train_corpus,
        train_comp=train_comp,
        val_rows=val_rows,
        bench_rows=bench_rows,
        enc=enc,
        dec=dec,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_path=args.out,
        snapshot_epoch=snap_ep,
        refresh_prompts=True,
        tag_name="RealBridge",
    )

    if args.run_scrambled_control:
        # Exact `arXiv:2612.26993` Section 3.2.2 negative control:
        # Shuffle `prompt` strings within each category `sig_id`, preserving prompt distribution,
        # latent target geometry, and category proportions while breaking semantic mapping.
        ctrl_rng = random.Random(4242)

        def _scramble_pool(
            pool: dict[str, list[dict[str, Any]]],
        ) -> dict[str, list[dict[str, Any]]]:
            out: dict[str, list[dict[str, Any]]] = {}
            for c, items in pool.items():
                prompts_c = [it["prompt"] for it in items]
                ctrl_rng.shuffle(prompts_c)
                out[c] = [
                    {**it, "prompt": p_scr, "hint_name": None}
                    for it, p_scr in zip(items, prompts_c)
                ]
            return out

        scr_corpus = _scramble_pool(train_corpus)
        scr_comp = _scramble_pool(train_comp)
        print(
            f"\nRunning scrambled-semantics control ({args.control_epochs} epochs, no model checkpoint saved)..."
        )
        _, _, scr_final = _train_bridge_loop(
            train_corpus=scr_corpus,
            train_comp=scr_comp,
            val_rows=val_rows,
            bench_rows=bench_rows,
            enc=enc,
            dec=dec,
            epochs=args.control_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            save_path=None,
            snapshot_epoch=None,
            refresh_prompts=False,
            tag_name="ScrambledCtrl",
        )
        ctrl_report = {
            "schema_version": 1,
            "paper_reference": "arXiv:2612.26993",
            "control_epochs": args.control_epochs,
            "final_epochs": args.epochs,
            "real_matched_epochs": real_matched,
            "real_final": real_final,
            "scrambled_control": scr_final,
        }
        args.control_out.parent.mkdir(parents=True, exist_ok=True)
        args.control_out.write_text(json.dumps(ctrl_report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved grounding control report -> {args.control_out}")

    emit_parity_fixture(best_bridge, args.parity_out)
    manifest = update_model_manifest(ROOT)
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(
        f"Saved {args.out} ({size_mb:.2f} MB), parity -> {args.parity_out}, manifest -> {manifest} "
        f"in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
