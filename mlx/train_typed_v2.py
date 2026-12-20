#!/usr/bin/env python3
"""Train end-to-end typed Wasm synthesis (`typed_spec_encoder_v1` + `typed_decoder_v2`) on MLX.

Stage 1 (Scaled SFT):
  Trains jointly on `mlx/data/typed_corpus_v3` (~69.7k unique typed programs) plus
  non-heldout lifted `#![no_std]` Rust->Wasm kernels (upweighted 8x) with balanced
  per-category epoch sampling, warmup+cosine LR, label smoothing, and I/O subset dropout.

Stage 2 (Execution-Verified RLVR / ReST-EM):
  Uses the pure-Rust `manifold` Wasmtime+SMT engine (`MANIFOLD_TYPED_WEIGHTS` &
  `MANIFOLD_TYPED_ENCODER`) to sample and verify candidate programs on train prompts,
  converting Wasmtime-verified solutions back into `TYPED_VOCAB_NAMES` tokens weighted
  by parsimony reward, then fine-tuning with KL anchoring to the Stage 1 SFT policy.

Strict anti-leakage guarantees exclude every `TypedBench_v1` task (by kernel name AND
exact `(sig_id, behavior_digest)`) from both SFT and RLVR training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import queue
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))

from model import TransformerBlock, _flatten_params, gelu_tanh  # noqa: E402
from oracle_client import repo_root  # noqa: E402
from quantize_f16 import quantize_file_hybrid_f16  # noqa: E402
from vc_mlx import Z_DIM, save_safetensors, update_model_manifest  # noqa: E402
from vectorcompiler import ManifoldClient, ManifoldError  # noqa: E402

TYPED_PAD_ID = 0
TYPED_BOS_ID = 1
MAX_TYPED_SEQ_LEN = 48
MAX_TYPED_PAIRS = 16
MAX_TYPED_PREFIX_PARTS = 8
TYPED_PAIR_FEAT_DIM = 48
TYPED_PAIR_FEAT_DIM_V2 = 56
MAX_TYPED_SIGS = 8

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
TYPED_VOCAB_SIZE_V2 = 85
TYPED_VOCAB_SIZE_V3 = 93
TYPED_VOCAB_SIZE_V4 = 97
TYPED_VOCAB_SIZE_V5 = 105
TYPED_VOCAB_SIZE_V6 = 120
TYPED_VOCAB_SIZE_V7 = 127
TYPED_VOCAB_SIZE = len(TYPED_VOCAB_NAMES)
TYPED_NAME_TO_ID = {name: i for i, name in enumerate(TYPED_VOCAB_NAMES)}

CAT_TO_SIG: dict[str, int] = {
    "i32_core": 0,
    "typed_i64": 1,
    "typed_f32": 2,
    "memory_i32": 3,
    "loop_i32": 4,
}
CATEGORIES: tuple[str, ...] = tuple(CAT_TO_SIG.keys())


def _kernel_is_heldout(name: str) -> bool:
    return (int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16) % 4) == 0


def _canonical_behavior_digest(sig_id: int, cases: list[dict[str, Any]]) -> str:
    norm = []
    for c in cases:
        item: dict[str, Any] = {
            "args": c.get("args", []),
            "expect": c.get("expect", {}),
        }
        if c.get("memory_hex"):
            item["memory_hex"] = str(c["memory_hex"]).lower()
        norm.append(item)
    payload = json.dumps(
        {"sig_id": int(sig_id), "cases": norm}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _encode_scalar_slot(item: dict[str, Any]) -> list[float]:
    ty = item.get("type", "i32")
    raw_val = item.get("value", 0)
    if ty == "i32":
        x = int(raw_val)
        x = ((x + (1 << 31)) % (1 << 32)) - (1 << 31)
        slog = math.copysign(math.log1p(abs(x)), x) / 25.0 if x != 0 else 0.0
        small = math.tanh(float(x) / 8.0)
        is_zero = 1.0 if x == 0 else 0.0
        is_neg = 1.0 if x < 0 else 0.0
        pop = bin(x & 0xFFFF_FFFF).count("1") / 32.0
        return [1.0, 0.0, 0.0, slog, small, is_zero, is_neg, pop]
    if ty == "i64":
        x = int(raw_val)
        x = ((x + (1 << 63)) % (1 << 64)) - (1 << 63)
        slog = math.copysign(math.log1p(abs(x)), x) / 45.0 if x != 0 else 0.0
        small = math.tanh(float(x) / 8.0)
        is_zero = 1.0 if x == 0 else 0.0
        is_neg = 1.0 if x < 0 else 0.0
        pop = bin(x & 0xFFFF_FFFF_FFFF_FFFF).count("1") / 64.0
        return [0.0, 1.0, 0.0, slog, small, is_zero, is_neg, pop]
    fv = float(np.float32(float(raw_val)))
    if not math.isfinite(fv):
        return [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 if math.copysign(1.0, fv) < 0 else 0.0, 1.0]
    slog = math.copysign(math.log1p(abs(fv)), fv) / 25.0 if fv != 0.0 else 0.0
    small = math.tanh(fv / 8.0)
    is_zero = 1.0 if fv == 0.0 else 0.0
    is_neg = 1.0 if math.copysign(1.0, fv) < 0 else 0.0
    return [0.0, 0.0, 1.0, slog, small, is_zero, is_neg, 0.0]


def encode_typed_pairs_np(
    num_params: int,
    result_type: str,
    cases: list[dict[str, Any]],
    *,
    has_memory: bool = False,
    has_locals: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Match `crates/vc-bridge/src/typed_encoder.rs::encode_typed_pairs` bit-for-bit."""
    feats = np.zeros((MAX_TYPED_PAIRS, TYPED_PAIR_FEAT_DIM), dtype=np.float32)
    mask = np.zeros((MAX_TYPED_PAIRS,), dtype=np.float32)

    arity_norm = float(min(num_params, 4)) / 4.0
    r_i32 = 1.0 if result_type == "i32" else 0.0
    r_i64 = 1.0 if result_type == "i64" else 0.0
    r_f32 = 1.0 if result_type == "f32" else 0.0
    loc_flag = 1.0 if has_locals else 0.0

    for idx, c in enumerate(cases[:MAX_TYPED_PAIRS]):
        row = [0.0] * TYPED_PAIR_FEAT_DIM
        for slot_i, arg in enumerate(c.get("args", [])[:4]):
            s = _encode_scalar_slot(arg)
            row[slot_i * 8 : (slot_i + 1) * 8] = s
        row[32:40] = _encode_scalar_slot(c["expect"])
        row[40] = arity_norm
        row[41] = r_i32
        row[42] = r_i64
        row[43] = r_f32
        row[44] = 1.0 if (has_memory or c.get("has_memory")) else 0.0
        row[45] = float(c.get("mem_in_nonzero_frac", 0.0))
        row[46] = float(c.get("mem_out_delta_frac", 0.0))
        row[47] = loc_flag
        feats[idx] = np.asarray(row, dtype=np.float32)
        mask[idx] = 1.0
    return feats, mask


def _memory_words_from_hex(mem_hex: str | None) -> list[bytes]:
    raw = bytes.fromhex((mem_hex or "")[:32])
    if len(raw) < 16:
        raw = raw + bytes(16 - len(raw))
    return [raw[i * 4 : (i + 1) * 4] for i in range(4)]


def encode_typed_pairs_v2_np(
    num_params: int,
    result_type: str,
    cases: list[dict[str, Any]],
    *,
    has_memory: bool = False,
    has_locals: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Match `crates/vc-bridge/src/typed_encoder.rs::encode_typed_pairs_v2` (56 dims) bit-for-bit."""
    base, mask = encode_typed_pairs_np(
        num_params, result_type, cases, has_memory=has_memory, has_locals=has_locals
    )
    feats = np.zeros((MAX_TYPED_PAIRS, TYPED_PAIR_FEAT_DIM_V2), dtype=np.float32)
    feats[:, :TYPED_PAIR_FEAT_DIM] = base
    for idx, c in enumerate(cases[:MAX_TYPED_PAIRS]):
        mem_hex = c.get("memory_hex")
        if not mem_hex:
            continue
        words = _memory_words_from_hex(str(mem_hex))
        for w, wb in enumerate(words):
            xi = struct.unpack("<i", wb)[0]
            feats[idx, 48 + w] = math.copysign(math.log1p(abs(xi)), xi) / 25.0 if xi != 0 else 0.0
            ff = struct.unpack("<f", wb)[0]
            feats[idx, 52 + w] = (
                math.copysign(math.log1p(abs(ff)), ff) / 25.0
                if (math.isfinite(ff) and ff != 0.0)
                else 0.0
            )
    return feats, mask


class TypedSpecEncoder(nn.Module):
    """Set-Transformer encoder for typed `(args -> expect)` pairs -> `z in R^256`."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        hidden: int = 256,
        max_sigs: int = MAX_TYPED_SIGS,
    ) -> None:
        super().__init__()
        self.cfg: dict[str, Any] = {
            "arch": "typed_spec_encoder_v1",
            "z_dim": z_dim,
            "hidden": hidden,
            "max_sigs": max_sigs,
        }
        self.pair_fc1 = nn.Linear(TYPED_PAIR_FEAT_DIM, hidden)
        self.pair_ln = nn.LayerNorm(hidden, eps=1e-5)
        self.attn1 = TransformerBlock(hidden, 4, hidden * 2)
        self.attn2 = TransformerBlock(hidden, 4, hidden * 2)
        self.attn_pool = nn.Linear(hidden, 1)
        self.sig_emb = nn.Embedding(max_sigs, hidden)
        self.out_fc1 = nn.Linear(hidden * 4, hidden)
        self.out_ln1 = nn.LayerNorm(hidden, eps=1e-5)
        self.out_fc2 = nn.Linear(hidden, z_dim)
        self.out_ln2 = nn.LayerNorm(z_dim, eps=1e-5)

    def __call__(
        self,
        pair_feats: mx.array,
        pair_mask: mx.array,
        sig_id: mx.array,
    ) -> mx.array:
        h = self.pair_ln(gelu_tanh(self.pair_fc1(pair_feats)))
        key_mask = (1.0 - pair_mask)[:, None, None, :] * -1e9
        h = self.attn1(h, key_mask)
        h = self.attn2(h, key_mask)

        m = pair_mask[..., None]
        mean_pool = (h * m).sum(axis=1) / mx.maximum(m.sum(axis=1), 1.0)
        very_neg = mx.full(h.shape, -1e9, dtype=h.dtype)
        max_pool = mx.where(m > 0.5, h, very_neg).max(axis=1)

        gate_logits = self.attn_pool(h) + (1.0 - m) * -1e9
        attn_w = mx.softmax(gate_logits, axis=1)
        attn_pool = (h * attn_w).sum(axis=1)

        s_emb = self.sig_emb(sig_id)
        cat = mx.concatenate([attn_pool, mean_pool, max_pool, s_emb], axis=-1)
        z = self.out_ln1(gelu_tanh(self.out_fc1(cat)))
        return self.out_ln2(self.out_fc2(z))


class TypedSpecEncoderCaftV2(nn.Module):
    """Hierarchical typed CAFT Set-Transformer encoder -> `(z_whole, parts[:8])`."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        hidden: int = 256,
        max_sigs: int = MAX_TYPED_SIGS,
        feat_dim: int = TYPED_PAIR_FEAT_DIM_V2,
    ) -> None:
        super().__init__()
        self.cfg: dict[str, Any] = {
            "arch": "typed_spec_encoder_caft_v2",
            "z_dim": z_dim,
            "hidden": hidden,
            "max_sigs": max_sigs,
            "pair_feat_dim": feat_dim,
        }
        self.pair_fc1 = nn.Linear(feat_dim, hidden)
        self.pair_ln = nn.LayerNorm(hidden, eps=1e-5)
        self.sub_fc = nn.Linear(hidden, hidden)
        self.sub_ln = nn.LayerNorm(hidden, eps=1e-5)
        self.adapter_fc1 = nn.Linear(hidden, hidden)
        self.adapter_fc2 = nn.Linear(hidden, hidden)
        self.adapter_ln = nn.LayerNorm(hidden, eps=1e-5)
        self.attn1 = TransformerBlock(hidden, 4, hidden * 2)
        self.attn2 = TransformerBlock(hidden, 4, hidden * 2)
        self.attn_pool = nn.Linear(hidden, 1)
        self.sig_emb = nn.Embedding(max_sigs, hidden)
        self.out_fc1 = nn.Linear(hidden * 4, hidden)
        self.out_ln1 = nn.LayerNorm(hidden, eps=1e-5)
        self.out_fc2 = nn.Linear(hidden, z_dim)
        self.out_ln2 = nn.LayerNorm(z_dim, eps=1e-5)

    def encode_with_parts(
        self,
        pair_feats: mx.array,
        pair_mask: mx.array,
        sig_id: mx.array,
    ) -> tuple[mx.array, mx.array]:
        h0 = self.pair_ln(gelu_tanh(self.pair_fc1(pair_feats)))
        s_sub = self.sub_ln(gelu_tanh(self.sub_fc(h0)))
        ad = self.adapter_fc2(gelu_tanh(self.adapter_fc1(s_sub)))
        h = self.adapter_ln(s_sub + ad)

        key_mask = (1.0 - pair_mask)[:, None, None, :] * -1e9
        h = self.attn1(h, key_mask)
        h = self.attn2(h, key_mask)

        m = pair_mask[..., None]
        mean_pool = (h * m).sum(axis=1) / mx.maximum(m.sum(axis=1), 1.0)
        very_neg = mx.full(h.shape, -1e9, dtype=h.dtype)
        max_pool = mx.where(m > 0.5, h, very_neg).max(axis=1)

        gate_logits = self.attn_pool(h) + (1.0 - m) * -1e9
        attn_w = mx.softmax(gate_logits, axis=1)
        attn_pool = (h * attn_w).sum(axis=1)

        s_emb = self.sig_emb(sig_id)
        cat = mx.concatenate([attn_pool, mean_pool, max_pool, s_emb], axis=-1)
        z = self.out_ln1(gelu_tanh(self.out_fc1(cat)))
        return self.out_ln2(self.out_fc2(z)), s_sub[:, :MAX_TYPED_PREFIX_PARTS, :]

    def __call__(
        self,
        pair_feats: mx.array,
        pair_mask: mx.array,
        sig_id: mx.array,
    ) -> mx.array:
        z_whole, _ = self.encode_with_parts(pair_feats, pair_mask, sig_id)
        return z_whole


class TypedProgramTransformerV2(nn.Module):
    """Causal Transformer for `typed_wasm` v2 (85-token vocab) matching Rust `TypedLatentDecoder`."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        vocab_size: int = TYPED_VOCAB_SIZE,
        max_seq_len: int = MAX_TYPED_SEQ_LEN,
        d_model: int = 192,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 384,
        max_sigs: int = MAX_TYPED_SIGS,
    ) -> None:
        super().__init__()
        self.cfg: dict[str, Any] = {
            "arch": "typed_program_transformer_v1",
            "z_dim": z_dim,
            "vocab_size": vocab_size,
            "max_seq_len": max_seq_len,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "max_sigs": max_sigs,
        }
        self.z_proj = nn.Linear(z_dim, d_model)
        self.sig_emb = nn.Embedding(max_sigs, d_model)
        self.z_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len + 1, d_model)
        self.blocks = [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward_logits(
        self,
        z: mx.array,
        sig_id: mx.array,
        input_tokens: mx.array,
    ) -> mx.array:
        z_tok = self.z_ln(self.z_proj(z) + self.sig_emb(sig_id))[:, None, :]
        t_tok = self.tok_emb(input_tokens)
        seq = mx.concatenate([z_tok, t_tok], axis=1)
        t_len = seq.shape[1]
        x = seq + self.pos_emb(mx.arange(t_len))[None, :, :]
        mask = mx.triu(mx.full((t_len, t_len), -1e9, dtype=mx.float32), k=1)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.ln_f(x)
        return self.lm_head(x[:, 1:, :])


class TypedProgramTransformerCaftV2(nn.Module):
    """Multi-part CAFT causal Transformer for `typed_wasm` matching Rust `TypedLatentDecoder`."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        vocab_size: int = TYPED_VOCAB_SIZE,
        max_seq_len: int = MAX_TYPED_SEQ_LEN,
        max_part_tokens: int = MAX_TYPED_PREFIX_PARTS,
        d_model: int = 192,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 384,
        max_sigs: int = MAX_TYPED_SIGS,
    ) -> None:
        super().__init__()
        self.max_part_tokens = max_part_tokens
        self.cfg: dict[str, Any] = {
            "arch": "typed_program_transformer_caft_v2",
            "z_dim": z_dim,
            "vocab_size": vocab_size,
            "max_seq_len": max_seq_len,
            "max_part_tokens": max_part_tokens,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "max_sigs": max_sigs,
        }
        self.z_proj = nn.Linear(z_dim, d_model)
        self.part_proj = nn.Linear(z_dim, d_model)
        self.part_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.sig_emb = nn.Embedding(max_sigs, d_model)
        self.z_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len + 1 + max_part_tokens, d_model)
        self.blocks = [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward_logits(
        self,
        z: mx.array,
        sig_id: mx.array,
        input_tokens: mx.array,
        parts: mx.array | None = None,
        part_mask: mx.array | None = None,
    ) -> mx.array:
        b = z.shape[0]
        p_max = self.max_part_tokens
        t_len = input_tokens.shape[1]
        z_tok = (self.z_ln(self.z_proj(z) + self.sig_emb(sig_id)))[:, None, :] + self.pos_emb(
            mx.array([0])
        )[None, :, :]
        if parts is None:
            parts = mx.zeros((b, p_max, z.shape[1]), dtype=mx.float32)
        if part_mask is None:
            part_mask = mx.zeros((b, p_max), dtype=mx.float32)
        p_tok = (
            self.part_ln(self.part_proj(parts)) + self.pos_emb(mx.arange(1, 1 + p_max))[None, :, :]
        )
        t_tok = (
            self.tok_emb(input_tokens)
            + self.pos_emb(mx.arange(1 + p_max, 1 + p_max + t_len))[None, :, :]
        )
        x = mx.concatenate([z_tok, p_tok, t_tok], axis=1)
        total_len = 1 + p_max + t_len
        causal = mx.triu(mx.full((total_len, total_len), -1e9, dtype=mx.float32), k=1)[
            None, None, :, :
        ]
        key_valid = mx.concatenate(
            [
                mx.ones((b, 1), dtype=mx.float32),
                part_mask,
                mx.ones((b, t_len), dtype=mx.float32),
            ],
            axis=1,
        )
        key_pad = (1.0 - key_valid)[:, None, None, :] * -1e9
        attn_mask = causal + key_pad
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = self.ln_f(x)
        return self.lm_head(x[:, 1 + p_max :, :])


class JointTypedCompiler(nn.Module):
    def __init__(self, arch: str = "v1") -> None:
        super().__init__()
        self.arch = arch
        if arch == "caft_v2":
            self.encoder: Any = TypedSpecEncoderCaftV2()
            self.decoder: Any = TypedProgramTransformerCaftV2()
        else:
            self.encoder = TypedSpecEncoder()
            self.decoder = TypedProgramTransformerV2()


def _ir_body_to_typed_ids(instrs: list[dict[str, Any]], out: list[int]) -> bool:
    for ins in instrs:
        op = ins.get("op")
        if op in ("local_get", "local_set"):
            name = f"{op}_{int(ins['index'])}"
        elif op in ("i32_const", "i64_const"):
            name = f"{op}_{int(ins['value'])}"
        elif op == "f32_const":
            val = float(ins["value"])
            if val == 0.0:
                name = "f32_const_0"
            elif val == 1.0:
                name = "f32_const_1"
            else:
                return False
        elif op == "br_if":
            name = f"br_if_{int(ins['depth'])}"
        elif op in ("i32_load", "i32_store", "f32_load", "f32_store"):
            name = f"{op}_{int(ins.get('offset', 0))}"
        elif op == "block":
            res = ins.get("result") or "void"
            b_name = f"block_{res}"
            if b_name not in TYPED_NAME_TO_ID:
                return False
            out.append(TYPED_NAME_TO_ID[b_name])
            if not _ir_body_to_typed_ids(ins.get("body", []), out):
                return False
            out.append(TYPED_NAME_TO_ID["end"])
            continue
        elif op == "loop":
            out.append(TYPED_NAME_TO_ID["loop_void"])
            if not _ir_body_to_typed_ids(ins.get("body", []), out):
                return False
            out.append(TYPED_NAME_TO_ID["end"])
            continue
        elif op == "if_else":
            res = ins.get("result") or "void"
            if_name = f"if_{res}"
            if if_name not in TYPED_NAME_TO_ID:
                return False
            out.append(TYPED_NAME_TO_ID[if_name])
            if not _ir_body_to_typed_ids(ins.get("then_body", []), out):
                return False
            eb = ins.get("else_body") or []
            if eb:
                out.append(TYPED_NAME_TO_ID["else"])
                if not _ir_body_to_typed_ids(eb, out):
                    return False
            out.append(TYPED_NAME_TO_ID["end"])
            continue
        else:
            name = str(op)

        tid = TYPED_NAME_TO_ID.get(name)
        if tid is None:
            return False
        out.append(tid)
    return True


def _load_anti_leakage_sets(suite_paths: list[Path]) -> tuple[set[str], set[tuple[int, str]]]:
    names: set[str] = set()
    digests: set[tuple[int, str]] = set()
    for suite_path in suite_paths:
        if suite_path.is_file():
            suite = json.loads(suite_path.read_text(encoding="utf-8"))
            for kname in suite.get("heldout_rust_kernels", []):
                names.add(str(kname))
            for t in suite.get("tasks", []):
                digests.add((int(t["sig_id"]), str(t["behavior_digest"])))
                if t.get("source") == "rust_kernel":
                    names.add(str(t["name"]))
    return names, digests


def _load_datasets(
    root: Path,
    corpus_dir: Path,
    val_dir: Path | None,
    suite_paths: list[Path],
    kernel_upweight: int = 10,
    *,
    extra_corpus_dirs: list[Path] | None = None,
    use_v2_feats: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    heldout_names, heldout_digests = _load_anti_leakage_sets(suite_paths)
    train_by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    feat_fn = encode_typed_pairs_v2_np if use_v2_feats else encode_typed_pairs_np

    # 1. Real #![no_std] Rust -> Wasm kernels (non-heldout only)
    lk_path = root / "benchmarks" / "typed_kernels" / "lifted_kernels.json"
    kept_kernels = 0
    if lk_path.is_file():
        lk = json.loads(lk_path.read_text(encoding="utf-8"))
        for k in lk.get("kernels", []):
            name = str(k["name"])
            if _kernel_is_heldout(name) or name in heldout_names:
                continue
            mod = k["module"]
            ids: list[int] = []
            if not _ir_body_to_typed_ids(mod["func"]["body"], ids):
                continue
            if not (2 <= len(ids) <= MAX_TYPED_SEQ_LEN):
                continue
            cat = str(k["category"])
            if cat not in train_by_cat:
                continue
            sid = CAT_TO_SIG[cat]
            cases = k.get("cases") or []
            digest = _canonical_behavior_digest(sid, cases)
            if (sid, digest) in heldout_digests:
                continue
            has_mem = bool(k.get("has_memory"))
            has_loc = bool(mod["func"].get("locals")) or bool(k.get("has_locals"))
            feats, mask = feat_fn(
                len(k["param_types"]),
                str(k["result_type"]),
                cases,
                has_memory=has_mem,
                has_locals=has_loc,
            )
            row = {
                "category": cat,
                "sig_id": sid,
                "param_types": list(k["param_types"]),
                "result_type": str(k["result_type"]),
                "locals": list(mod["func"].get("locals") or []),
                "memory_pages": mod.get("memory_pages") or (1 if has_mem else None),
                "has_memory": has_mem,
                "has_locals": has_loc,
                "tokens": ids,
                "feats": feats,
                "mask": mask,
                "cases": cases,
                "is_kernel": True,
                "name": name,
            }
            kept_kernels += 1
            for _ in range(kernel_upweight):
                train_by_cat[cat].append(row)

    # 2. Scaled generated typed corpus
    corpus_dirs = [corpus_dir, *(extra_corpus_dirs or [])]
    skipped_leaked = 0
    skipped_dups = 0
    seen_train: set[tuple[int, str]] = set()
    for cdir in corpus_dirs:
        manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
        for shard in manifest["shards"]:
            with (cdir / shard).open("r", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    cat = str(r["category"])
                    if cat not in train_by_cat:
                        continue
                    tok_names = r.get("typed_token_names") or []
                    ids = [TYPED_NAME_TO_ID[n] for n in tok_names if n in TYPED_NAME_TO_ID]
                    if len(ids) != len(tok_names) or not (2 <= len(ids) <= MAX_TYPED_SEQ_LEN):
                        continue
                    sid = int(r["sig_id"])
                    cases = r["cases"]
                    digest = _canonical_behavior_digest(sid, cases)
                    if (sid, digest) in heldout_digests:
                        skipped_leaked += 1
                        continue
                    if (sid, digest) in seen_train:
                        skipped_dups += 1
                        continue
                    seen_train.add((sid, digest))
                    mod = r.get("module") or {}
                    func = mod.get("func") or {}
                    locals_list = list(func.get("locals") or [])
                    has_mem = bool(r["has_memory"])
                    has_loc = bool(r["has_locals"]) or bool(locals_list)
                    feats, mask = feat_fn(
                        int(r["num_params"]),
                        str(r["result_type"]),
                        cases,
                        has_memory=has_mem,
                        has_locals=has_loc,
                    )
                    train_by_cat[cat].append(
                        {
                            "category": cat,
                            "sig_id": sid,
                            "param_types": list(r["param_types"]),
                            "result_type": str(r["result_type"]),
                            "locals": locals_list,
                            "memory_pages": mod.get("memory_pages") or (1 if has_mem else None),
                            "has_memory": has_mem,
                            "has_locals": has_loc,
                            "tokens": ids,
                            "feats": feats,
                            "mask": mask,
                            "cases": cases,
                            "is_kernel": False,
                        }
                    )

    # 3. Held-out disjoint validation rows
    val_rows: list[dict[str, Any]] = []
    if val_dir is not None and val_dir.is_dir():
        for sp in sorted(val_dir.glob("typed_shard_*.jsonl")):
            with sp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    tok_names = r.get("typed_token_names") or []
                    ids = [TYPED_NAME_TO_ID[n] for n in tok_names if n in TYPED_NAME_TO_ID]
                    if len(ids) != len(tok_names) or not (2 <= len(ids) <= MAX_TYPED_SEQ_LEN):
                        continue
                    sid = int(r["sig_id"])
                    cases = r["cases"]
                    if (sid, _canonical_behavior_digest(sid, cases)) in heldout_digests:
                        continue
                    feats, mask = feat_fn(
                        int(r["num_params"]),
                        str(r["result_type"]),
                        cases,
                        has_memory=bool(r["has_memory"]),
                        has_locals=bool(r["has_locals"]),
                    )
                    val_rows.append(
                        {
                            "category": str(r["category"]),
                            "sig_id": sid,
                            "tokens": ids,
                            "feats": feats,
                            "mask": mask,
                        }
                    )

    cat_summary = {c: len(v) for c, v in train_by_cat.items()}
    print(
        f"Loaded train pools (with {kept_kernels} non-heldout kernels x{kernel_upweight}, "
        f"filtered_leaks={skipped_leaked}, filtered_dups={skipped_dups}): {cat_summary} | "
        f"val_rows={len(val_rows)}"
    )
    return train_by_cat, val_rows


def _pack_rows(
    items: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(items)
    feats = np.stack([r["feats"] for r in items], axis=0)
    masks = np.stack([r["mask"] for r in items], axis=0)
    sigs = np.asarray([r["sig_id"] for r in items], dtype=np.int32)
    inp = np.full((n, MAX_TYPED_SEQ_LEN), TYPED_PAD_ID, dtype=np.int32)
    tgt = np.full((n, MAX_TYPED_SEQ_LEN), TYPED_PAD_ID, dtype=np.int32)
    wts = np.asarray([float(r.get("weight", 1.0)) for r in items], dtype=np.float32)
    for i, r in enumerate(items):
        toks = r["tokens"]
        inp_seq = [TYPED_BOS_ID, *toks[:-1]]
        inp[i, : len(inp_seq)] = inp_seq
        tgt[i, : len(toks)] = toks
    return feats, masks, sigs, inp, tgt, wts


def _sample_balanced_epoch(
    train_by_cat: dict[str, list[dict[str, Any]]],
    per_cat: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    for cat in CATEGORIES:
        pool = train_by_cat[cat]
        if not pool:
            continue
        if len(pool) >= per_cat:
            idxs = rng.choice(len(pool), size=per_cat, replace=False)
        else:
            reps = (per_cat // len(pool)) + 1
            idxs_list: list[int] = []
            for _ in range(reps):
                p = rng.permutation(len(pool)).tolist()
                idxs_list.extend(p)
            idxs = np.asarray(idxs_list[:per_cat], dtype=np.int64)
        for idx in idxs:
            chosen.append(pool[int(idx)])
    perm = rng.permutation(len(chosen))
    return [chosen[int(i)] for i in perm]


def _apply_io_dropout(
    fb: np.ndarray, mb: np.ndarray, rng: np.random.Generator, prob: float
) -> tuple[np.ndarray, np.ndarray]:
    if prob <= 0.0 or rng.random() >= prob:
        return fb, mb
    fb_out = fb.copy()
    mb_out = mb.copy()
    for i in range(mb_out.shape[0]):
        valid_idx = np.flatnonzero(mb_out[i] > 0.5)
        n_valid = len(valid_idx)
        if n_valid <= 4:
            continue
        max_keep = max(3, round(0.8 * n_valid))
        keep_n = int(rng.integers(3, max_keep + 1))
        if keep_n < n_valid:
            drop_sel = rng.choice(valid_idx, size=n_valid - keep_n, replace=False)
            mb_out[i, drop_sel] = 0.0
            fb_out[i, drop_sel, :] = 0.0
    return fb_out, mb_out


def _eval_token_accuracy(
    joint: JointTypedCompiler,
    va_f: np.ndarray,
    va_m: np.ndarray,
    va_s: np.ndarray,
    va_i: np.ndarray,
    va_t: np.ndarray,
    va_cats: list[str],
) -> tuple[float, dict[str, float]]:
    if len(va_cats) == 0:
        return 0.0, {}
    by_cat_hit: dict[str, int] = {c: 0 for c in CATEGORIES}
    by_cat_tot: dict[str, int] = {c: 0 for c in CATEGORIES}
    for s in range(0, len(va_cats), 128):
        e = min(s + 128, len(va_cats))
        fb = mx.array(va_f[s:e])
        mb = mx.array(va_m[s:e])
        sb = mx.array(va_s[s:e])
        ib = mx.array(va_i[s:e])
        if joint.arch == "caft_v2":
            z, parts = joint.encoder.encode_with_parts(fb, mb, sb)
            p_mask = mb[:, :MAX_TYPED_PREFIX_PARTS]
            lg = joint.decoder.forward_logits(z, sb, ib, parts=parts, part_mask=p_mask)
        else:
            z = joint.encoder(fb, mb, sb)
            lg = joint.decoder.forward_logits(z, sb, ib)
        preds = mx.argmax(lg, axis=-1)
        mx.eval(preds)
        preds_np = np.asarray(preds.tolist(), dtype=np.int32)
        for j in range(e - s):
            cat = va_cats[s + j]
            valid = va_t[s + j] != TYPED_PAD_ID
            hits = int(np.sum((preds_np[j] == va_t[s + j]) & valid))
            tot = int(np.sum(valid))
            by_cat_hit[cat] = by_cat_hit.get(cat, 0) + hits
            by_cat_tot[cat] = by_cat_tot.get(cat, 0) + tot
    all_hit = sum(by_cat_hit.values())
    all_tot = sum(by_cat_tot.values())
    per_cat = {
        c: round(by_cat_hit[c] / by_cat_tot[c], 4) for c in CATEGORIES if by_cat_tot.get(c, 0) > 0
    }
    return round(all_hit / max(all_tot, 1), 4), per_cat


def _save_joint_pair(
    joint: JointTypedCompiler,
    out_dir: Path,
    *,
    quantize_f16: bool = True,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_path = out_dir / "typed_spec_encoder_v1.safetensors"
    dec_path = out_dir / "typed_decoder_v2.safetensors"
    enc_meta = {k: str(v) for k, v in joint.encoder.cfg.items()}
    dec_meta = {k: str(v) for k, v in joint.decoder.cfg.items()}
    save_safetensors(
        _flatten_params(joint.encoder.parameters()), enc_path, metadata=enc_meta, dtype="f32"
    )
    save_safetensors(
        _flatten_params(joint.decoder.parameters()), dec_path, metadata=dec_meta, dtype="f32"
    )
    if quantize_f16:
        quantize_file_hybrid_f16(enc_path)
        quantize_file_hybrid_f16(dec_path)
    return enc_path, dec_path


def _snapshot_weights(module: nn.Module) -> list[tuple[str, mx.array]]:
    flat = _flatten_params(module.parameters())
    mx.eval(*flat.values())
    return [(k, mx.array(v)) for k, v in flat.items()]


def _collect_rlvr_winners(
    train_by_cat: dict[str, list[dict[str, Any]]],
    enc_path: Path,
    dec_path: Path,
    binary: Path,
    n_prompts: int,
    workers: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    prompts: list[dict[str, Any]] = []
    per_cat = max(1, n_prompts // len(CATEGORIES))
    for cat in CATEGORIES:
        # Deduplicate multi-op prompts (`len(tokens) >= 5`), prioritizing non-heldout kernels
        kernels = [r for r in train_by_cat[cat] if r.get("is_kernel") and len(r["tokens"]) >= 5]
        synth = [r for r in train_by_cat[cat] if (not r.get("is_kernel")) and len(r["tokens"]) >= 5]
        seen_names: set[str] = set()
        unique_kernels: list[dict[str, Any]] = []
        for k in kernels:
            kn = str(k.get("name", ""))
            if kn not in seen_names:
                seen_names.add(kn)
                unique_kernels.append(k)
        need = max(0, per_cat - len(unique_kernels))
        picked_synth: list[dict[str, Any]] = []
        if synth and need > 0:
            idxs = rng.choice(len(synth), size=min(need, len(synth)), replace=False)
            picked_synth = [synth[int(i)] for i in idxs]
        prompts.extend((unique_kernels + picked_synth)[:per_cat])

    client_pool: queue.Queue[ManifoldClient] = queue.Queue()
    clients: list[ManifoldClient] = []
    for _ in range(max(1, workers)):
        c = ManifoldClient(
            binary=binary,
            typed_weights=dec_path,
            typed_encoder=enc_path,
        )
        clients.append(c)
        client_pool.put(c)

    def run_prompt(idx_row: tuple[int, dict[str, Any]]) -> dict[str, Any] | None:
        idx, r = idx_row
        c = client_pool.get()
        try:
            cases = r["cases"]
            pub = cases[:8] if len(cases) > 8 else cases
            res = c.synth(
                typed_cases=pub,
                param_types=r["param_types"],
                result_type=r["result_type"],
                locals=r["locals"] or None,
                memory_pages=r["memory_pages"],
                solver="z3",
                smc_particles=24,
                pop_size=24,
                max_iters=5,
                seed=idx + 1,
            )
            if not res.get("ok") or res.get("link_strategy") != "typed_wasm":
                return None
            mod = res.get("module")
            if not isinstance(mod, dict):
                return None
            cand_ids: list[int] = []
            if not _ir_body_to_typed_ids(mod["func"]["body"], cand_ids):
                return None
            ref_len = len(r["tokens"])
            if not (2 <= len(cand_ids) <= MAX_TYPED_SEQ_LEN) or len(cand_ids) > ref_len + 8:
                return None
            # Verify across all cases (including any held-out train cases beyond first 8)
            for extra in cases[8:]:
                chk = c.run(
                    ir=mod,
                    typed_args=extra["args"],
                    memory_hex=extra.get("memory_hex"),
                    fuel=100_000,
                )
                if not chk.get("ok"):
                    return None
                gs = chk.get("result_scalar") or {}
                exp = extra["expect"]
                if gs.get("type") != exp.get("type"):
                    return None
                if exp.get("type") == "f32":
                    if abs(float(gs.get("value", 0.0)) - float(exp.get("value", 0.0))) > 1e-5:
                        return None
                elif int(gs.get("value", 0)) != int(exp.get("value", 0)):
                    return None
            parsimony = 1.0 + 0.35 * max(0.0, float(ref_len - len(cand_ids)) / max(ref_len, 1))
            weight = min(1.5, parsimony)
            return {
                "category": r["category"],
                "sig_id": r["sig_id"],
                "tokens": cand_ids,
                "feats": r["feats"],
                "mask": r["mask"],
                "weight": weight,
                "shorter": len(cand_ids) < ref_len,
            }
        except ManifoldError:
            return None
        finally:
            client_pool.put(c)

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            results = list(ex.map(run_prompt, list(enumerate(prompts))))
    finally:
        for c in clients:
            c.close()

    winners = [w for w in results if w is not None]
    shorter = sum(1 for w in winners if w.get("shorter"))
    print(
        f"Stage 2 RLVR harvest: verified={len(winners)}/{len(prompts)} "
        f"({len(winners) / max(len(prompts), 1):.1%}), strictly_shorter={shorter}"
    )
    return winners


def load_typed_models(
    enc_path: Path, dec_path: Path
) -> tuple[
    TypedSpecEncoder | TypedSpecEncoderCaftV2,
    TypedProgramTransformerV2 | TypedProgramTransformerCaftV2,
]:
    enc_w = mx.load(str(enc_path))
    dec_w = mx.load(str(dec_path))
    enc: TypedSpecEncoder | TypedSpecEncoderCaftV2 = (
        TypedSpecEncoderCaftV2() if "sub_fc.weight" in enc_w else TypedSpecEncoder()
    )
    dec_vocab = int(dec_w["tok_emb.weight"].shape[0])
    dec: TypedProgramTransformerV2 | TypedProgramTransformerCaftV2 = (
        TypedProgramTransformerCaftV2(vocab_size=dec_vocab)
        if "part_proj.weight" in dec_w
        else TypedProgramTransformerV2(vocab_size=dec_vocab)
    )
    enc.load_weights([(k, v.astype(mx.float32)) for k, v in enc_w.items()])
    dec.load_weights([(k, v.astype(mx.float32)) for k, v in dec_w.items()])
    mx.eval(enc.parameters(), dec.parameters())
    return enc, dec


def emit_parity_fixture(
    root: Path,
    enc: TypedSpecEncoder | TypedSpecEncoderCaftV2,
    dec: TypedProgramTransformerV2 | TypedProgramTransformerCaftV2,
) -> Path:
    parity_path = root / "benchmarks" / "fixtures" / "typed_v2_parity.json"
    is_caft = isinstance(enc, TypedSpecEncoderCaftV2) and isinstance(
        dec, TypedProgramTransformerCaftV2
    )
    feat_fn = (
        encode_typed_pairs_v2_np
        if isinstance(enc, TypedSpecEncoderCaftV2)
        else encode_typed_pairs_np
    )
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cat_configs: dict[str, dict[str, Any]] = {
            "i32_core": {
                "params": ["i32", "i32"],
                "result": "i32",
                "locals": [],
                "memory_pages": None,
                "max_control_depth": 2,
            },
            "typed_i64": {
                "params": ["i64", "i64"],
                "result": "i64",
                "locals": [],
                "memory_pages": None,
                "max_control_depth": 2,
            },
            "typed_f32": {
                "params": ["f32", "f32"],
                "result": "f32",
                "locals": [],
                "memory_pages": None,
                "max_control_depth": 2,
            },
            "memory_i32": {
                "params": ["i32", "i32"],
                "result": "i32",
                "locals": [],
                "memory_pages": 1,
                "max_control_depth": 2,
            },
            "loop_i32": {
                "params": ["i32", "i32"],
                "result": "i32",
                "locals": ["i32"],
                "memory_pages": None,
                "max_control_depth": 2,
            },
        }
        parity_cases: list[dict[str, Any]] = []
        sample_cases_by_cat: dict[str, list[dict[str, Any]]] = {
            "i32_core": [
                {
                    "args": [{"type": "i32", "value": 10}, {"type": "i32", "value": 12}],
                    "expect": {"type": "i32", "value": 22},
                },
                {
                    "args": [{"type": "i32", "value": -5}, {"type": "i32", "value": 5}],
                    "expect": {"type": "i32", "value": 0},
                },
            ],
            "typed_i64": [
                {
                    "args": [{"type": "i64", "value": 1000000000000}, {"type": "i64", "value": 7}],
                    "expect": {"type": "i64", "value": 1000000000007},
                },
                {
                    "args": [{"type": "i64", "value": -42}, {"type": "i64", "value": 42}],
                    "expect": {"type": "i64", "value": 0},
                },
            ],
            "typed_f32": [
                {
                    "args": [{"type": "f32", "value": 1.5}, {"type": "f32", "value": 2.5}],
                    "expect": {"type": "f32", "value": 4.0},
                },
                {
                    "args": [{"type": "f32", "value": -3.0}, {"type": "f32", "value": 1.0}],
                    "expect": {"type": "f32", "value": -2.0},
                },
            ],
            "memory_i32": [
                {
                    "args": [{"type": "i32", "value": 5}, {"type": "i32", "value": 3}],
                    "expect": {"type": "i32", "value": 8},
                },
                {
                    "args": [{"type": "i32", "value": 10}, {"type": "i32", "value": 2}],
                    "expect": {"type": "i32", "value": 12},
                },
            ],
            "loop_i32": [
                {
                    "args": [{"type": "i32", "value": 0}, {"type": "i32", "value": 2}],
                    "expect": {"type": "i32", "value": 4},
                },
                {
                    "args": [{"type": "i32", "value": 10}, {"type": "i32", "value": 3}],
                    "expect": {"type": "i32", "value": 16},
                },
            ],
        }
        for cat, sid in CAT_TO_SIG.items():
            cfg = cat_configs[cat]
            cases = sample_cases_by_cat[cat]
            feats_np, mask_np = feat_fn(
                len(cfg["params"]),
                cfg["result"],
                cases,
                has_memory=cfg["memory_pages"] is not None,
                has_locals=bool(cfg["locals"]),
            )
            if is_caft:
                z_all, parts_all = enc.encode_with_parts(
                    mx.array(feats_np[None, :, :]),
                    mx.array(mask_np[None, :]),
                    mx.array([sid], dtype=mx.int32),
                )
                z_vec = z_all[0]
                p_mask = mx.array(mask_np[None, :MAX_TYPED_PREFIX_PARTS])
                lg = dec.forward_logits(
                    z_vec[None, :],
                    mx.array([sid], dtype=mx.int32),
                    mx.full((1, 1), TYPED_BOS_ID, dtype=mx.int32),
                    parts=parts_all,
                    part_mask=p_mask,
                )[0, 0]
                mx.eval(z_vec, parts_all, lg)
                n_act = min(len(cases), MAX_TYPED_PREFIX_PARTS)
                parts_out = [
                    [round(float(v), 7) for v in row] for row in parts_all[0, :n_act].tolist()
                ]
            else:
                z_vec = enc(
                    mx.array(feats_np[None, :, :]),
                    mx.array(mask_np[None, :]),
                    mx.array([sid], dtype=mx.int32),
                )[0]
                lg = dec.forward_logits(
                    z_vec[None, :],
                    mx.array([sid], dtype=mx.int32),
                    mx.full((1, 1), TYPED_BOS_ID, dtype=mx.int32),
                )[0, 0]
                mx.eval(z_vec, lg)
                parts_out = []
            entry: dict[str, Any] = {
                "category": cat,
                "sig_id": sid,
                "cfg": cfg,
                "io_cases": cases,
                "z": [round(float(v), 7) for v in z_vec.tolist()],
                "mlx_step0_logits": [round(float(v), 7) for v in lg.tolist()],
            }
            if parts_out:
                entry["parts"] = parts_out
            parity_cases.append(entry)
    finally:
        mx.set_default_device(prev_dev)

    parity_path.parent.mkdir(parents=True, exist_ok=True)
    parity_path.write_text(
        json.dumps({"schema_version": 2, "cases": parity_cases}, indent=2) + "\n",
        encoding="utf-8",
    )
    return parity_path


def _lr_at_step(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    if total_steps <= 1:
        return peak_lr
    if warmup_steps > 0 and step < warmup_steps:
        return min_lr + (peak_lr - min_lr) * (float(step + 1) / float(warmup_steps))
    progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train scaled SFT + Verified RLVR for typed_wasm v2."
    )
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "mlx" / "data" / "typed_corpus_v3"
    )
    parser.add_argument(
        "--extra-corpus-dir",
        type=Path,
        action="append",
        default=[],
        help="Additional generated typed corpus directories to merge and deduplicate.",
    )
    parser.add_argument("--init-enc", type=Path, default=None)
    parser.add_argument("--init-dec", type=Path, default=None)
    parser.add_argument("--val-dir", type=Path, default=ROOT / "mlx" / "data" / "typed_eval_raw")
    parser.add_argument(
        "--suite", type=Path, default=ROOT / "benchmarks" / "typed_bench_v1" / "suite.json"
    )
    parser.add_argument(
        "--extra-suite",
        type=Path,
        action="append",
        default=[],
        help="Additional benchmark suites to exclude from train/val splits.",
    )
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--per-cat-epoch", type=int, default=10_000)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--io-dropout", type=float, default=0.5)
    parser.add_argument("--rlvr-prompts", type=int, default=450)
    parser.add_argument("--rlvr-epochs", type=int, default=5)
    parser.add_argument("--rlvr-lr", type=float, default=8e-5)
    parser.add_argument("--kl-beta", type=float, default=0.05)
    parser.add_argument("--star-replay-ratio", type=float, default=0.75)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--arch", choices=["v1", "caft_v2"], default="caft_v2")
    parser.add_argument("--sft-dir", type=Path, default=Path("/tmp/vc-typed-sft"))
    parser.add_argument("--candidate-dir", type=Path, default=Path("/tmp/vc-typed-cand"))
    parser.add_argument("--emit-parity-only", action="store_true")
    args = parser.parse_args()

    root = repo_root()
    if args.emit_parity_only:
        enc, dec = load_typed_models(
            root / "models" / "typed_spec_encoder_v1.safetensors",
            root / "models" / "typed_decoder_v2.safetensors",
        )
        pp = emit_parity_fixture(root, enc, dec)
        mp = update_model_manifest(root)
        print(f"Updated parity fixture -> {pp} and manifest -> {mp}")
        return

    t0 = time.perf_counter()
    use_caft = args.arch == "caft_v2"
    suite_paths = [p for p in [args.suite, *args.extra_suite] if p is not None]
    train_by_cat, val_rows = _load_datasets(
        root,
        args.corpus_dir,
        args.val_dir,
        suite_paths,
        extra_corpus_dirs=args.extra_corpus_dir,
        use_v2_feats=use_caft,
    )
    va_f, va_m, va_s, va_i, va_t, _ = _pack_rows(val_rows)
    va_cats = [str(r["category"]) for r in val_rows]

    mx.random.seed(42)
    joint = JointTypedCompiler(arch=args.arch)
    if args.init_enc is not None:
        enc_w = mx.load(str(args.init_enc))
        joint.encoder.load_weights([(k, v.astype(mx.float32)) for k, v in enc_w.items()])
    if args.init_dec is not None:
        dec_w = mx.load(str(args.init_dec))
        joint.decoder.load_weights([(k, v.astype(mx.float32)) for k, v in dec_w.items()])
    mx.eval(joint.parameters())

    steps_per_ep = max(1, (args.per_cat_epoch * len(CATEGORIES)) // args.batch_size)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = args.warmup_epochs * steps_per_ep
    opt = optim.AdamW(learning_rate=args.lr, weight_decay=1e-4)
    eps = float(args.label_smoothing)

    def sft_loss_fn(
        m: JointTypedCompiler,
        fb: mx.array,
        mb: mx.array,
        sb: mx.array,
        ib: mx.array,
        tb: mx.array,
    ) -> mx.array:
        if m.arch == "caft_v2":
            z, parts = m.encoder.encode_with_parts(fb, mb, sb)
            p_mask = mb[:, :MAX_TYPED_PREFIX_PARTS]
            logits = m.decoder.forward_logits(z, sb, ib, parts=parts, part_mask=p_mask)
        else:
            z = m.encoder(fb, mb, sb)
            logits = m.decoder.forward_logits(z, sb, ib)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        target_lp = mx.take_along_axis(log_probs, tb[..., None], axis=-1).squeeze(-1)
        nll = -target_lp
        smooth = -mx.mean(log_probs, axis=-1)
        tok_loss = (1.0 - eps) * nll + eps * smooth
        mask = (tb != TYPED_PAD_ID).astype(mx.float32)
        ce_loss = mx.sum(tok_loss * mask) / mx.maximum(mx.sum(mask), 1.0)
        z_norm = mx.sqrt(mx.maximum(mx.sum(z * z, axis=-1), 1e-12))
        reg = mx.mean((z_norm - 8.0) ** 2) * 1e-3
        return ce_loss + reg

    sft_loss_and_grad = nn.value_and_grad(joint, sft_loss_fn)
    rng = np.random.default_rng(123)

    best_val_acc = -1.0
    best_enc_snap: list[tuple[str, mx.array]] | None = None
    best_dec_snap: list[tuple[str, mx.array]] | None = None
    global_step = 0
    final_sft_loss = 0.0

    for ep in range(args.epochs):
        ep_rows = _sample_balanced_epoch(train_by_cat, args.per_cat_epoch, rng)
        ep_f, ep_m, ep_s, ep_i, ep_t, _ = _pack_rows(ep_rows)
        ep_losses: list[float] = []
        for s in range(0, len(ep_rows), args.batch_size):
            e = min(s + args.batch_size, len(ep_rows))
            if e - s < 16:
                continue
            cur_lr = _lr_at_step(global_step, total_steps, warmup_steps, args.lr, args.min_lr)
            opt.learning_rate = cur_lr
            fb_b, mb_b = _apply_io_dropout(ep_f[s:e], ep_m[s:e], rng, args.io_dropout)
            lv, grads = sft_loss_and_grad(
                joint,
                mx.array(fb_b),
                mx.array(mb_b),
                mx.array(ep_s[s:e]),
                mx.array(ep_i[s:e]),
                mx.array(ep_t[s:e]),
            )
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(joint, grads)
            mx.eval(joint.parameters(), opt.state, lv)
            ep_losses.append(float(lv.item()))
            global_step += 1

        final_sft_loss = float(np.mean(ep_losses))
        if not math.isfinite(final_sft_loss):
            raise RuntimeError(f"NaN/Inf SFT loss at epoch {ep + 1}")

        should_eval = (ep == 0) or ((ep + 1) % 3 == 0) or (ep + 1 == args.epochs)
        if should_eval and len(val_rows) > 0:
            val_acc, val_cats = _eval_token_accuracy(joint, va_f, va_m, va_s, va_i, va_t, va_cats)
            mark = ""
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_enc_snap = _snapshot_weights(joint.encoder)
                best_dec_snap = _snapshot_weights(joint.decoder)
                mark = " [best]"
            print(
                f"SFT epoch {ep + 1:2d}/{args.epochs}: loss={final_sft_loss:.4f} "
                f"val_acc={val_acc:.4f} {val_cats}{mark}"
            )
        else:
            print(f"SFT epoch {ep + 1:2d}/{args.epochs}: loss={final_sft_loss:.4f}")

    if best_enc_snap is not None and best_dec_snap is not None:
        joint.encoder.load_weights(best_enc_snap)
        joint.decoder.load_weights(best_dec_snap)
        mx.eval(joint.parameters())

    sft_enc_path, sft_dec_path = _save_joint_pair(joint, args.sft_dir, quantize_f16=True)
    print(f"Stage 1 SFT best val_acc={best_val_acc:.4f} saved to {args.sft_dir}")

    # Stage 2: Execution-Verified RLVR / ReST-EM
    if args.rlvr_prompts > 0 and args.rlvr_epochs > 0 and args.binary.is_file():
        rlvr_winners = _collect_rlvr_winners(
            train_by_cat,
            sft_enc_path,
            sft_dec_path,
            args.binary,
            args.rlvr_prompts,
            args.workers,
        )
        if len(rlvr_winners) >= 20:
            ref_compiler = JointTypedCompiler(arch=args.arch)
            ref_compiler.encoder.load_weights(_snapshot_weights(joint.encoder))
            ref_compiler.decoder.load_weights(_snapshot_weights(joint.decoder))
            mx.eval(ref_compiler.parameters())

            rw_f, rw_m, rw_s, rw_i, rw_t, rw_w = _pack_rows(rlvr_winners)
            rl_opt = optim.AdamW(learning_rate=args.rlvr_lr, weight_decay=1e-4)
            kl_beta = float(args.kl_beta)
            replay_ratio = min(0.95, max(0.0, float(args.star_replay_ratio)))
            win_bs = max(8, round(args.batch_size * (1.0 - replay_ratio)))
            replay_bs = max(8, args.batch_size - win_bs)
            per_cat_rp = max(
                600,
                ((len(rlvr_winners) * replay_bs) // max(1, win_bs)) // len(CATEGORIES) + 150,
            )

            def rlvr_loss_fn(
                m: JointTypedCompiler,
                fb: mx.array,
                mb: mx.array,
                sb: mx.array,
                ib: mx.array,
                tb: mx.array,
                wb: mx.array,
            ) -> mx.array:
                if m.arch == "caft_v2":
                    z, parts = m.encoder.encode_with_parts(fb, mb, sb)
                    p_mask = mb[:, :MAX_TYPED_PREFIX_PARTS]
                    logits = m.decoder.forward_logits(z, sb, ib, parts=parts, part_mask=p_mask)
                else:
                    z = m.encoder(fb, mb, sb)
                    logits = m.decoder.forward_logits(z, sb, ib)
                log_p_new = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                target_lp = mx.take_along_axis(log_p_new, tb[..., None], axis=-1).squeeze(-1)
                mask = (tb != TYPED_PAD_ID).astype(mx.float32)
                nll = -target_lp * wb[:, None]
                ce = mx.sum(nll * mask) / mx.maximum(mx.sum(mask), 1.0)

                if ref_compiler.arch == "caft_v2":
                    zr, pr = ref_compiler.encoder.encode_with_parts(fb, mb, sb)
                    ref_logits = mx.stop_gradient(
                        ref_compiler.decoder.forward_logits(
                            zr, sb, ib, parts=pr, part_mask=mb[:, :MAX_TYPED_PREFIX_PARTS]
                        )
                    )
                else:
                    z_ref = mx.stop_gradient(ref_compiler.encoder(fb, mb, sb))
                    ref_logits = mx.stop_gradient(
                        ref_compiler.decoder.forward_logits(z_ref, sb, ib)
                    )
                log_p_ref = ref_logits - mx.logsumexp(ref_logits, axis=-1, keepdims=True)
                p_ref = mx.exp(log_p_ref)
                kl_tok = mx.sum(p_ref * (log_p_ref - log_p_new), axis=-1)
                kl = mx.sum(kl_tok * mask) / mx.maximum(mx.sum(mask), 1.0)
                return ce + kl_beta * kl

            rlvr_loss_and_grad = nn.value_and_grad(joint, rlvr_loss_fn)
            n_rl_steps = args.rlvr_epochs * max(1, (len(rlvr_winners) + win_bs - 1) // win_bs)
            rl_step = 0
            best_rl_acc = best_val_acc
            best_s2_enc = _snapshot_weights(joint.encoder)
            best_s2_dec = _snapshot_weights(joint.decoder)
            best_s2_acc = -1.0

            for rep in range(args.rlvr_epochs):
                replay_rows = _sample_balanced_epoch(train_by_cat, per_cat_rp, rng)
                rp_f, rp_m, rp_s, rp_i, rp_t, rp_w = _pack_rows(replay_rows)
                rw_perm = rng.permutation(len(rlvr_winners))
                rp_perm = rng.permutation(len(replay_rows))
                ep_losses = []
                rp_cursor = 0
                for start_w in range(0, len(rlvr_winners), win_bs):
                    wi = rw_perm[start_w : start_w + win_bs]
                    if len(wi) < 4:
                        continue
                    rp_need = max(4, round(len(wi) * replay_bs / max(1, win_bs)))
                    if rp_cursor + rp_need > len(rp_perm):
                        rp_perm = rng.permutation(len(replay_rows))
                        rp_cursor = 0
                    ri = rp_perm[rp_cursor : rp_cursor + rp_need]
                    rp_cursor += rp_need
                    fb = np.concatenate([rw_f[wi], rp_f[ri]], axis=0)
                    mb = np.concatenate([rw_m[wi], rp_m[ri]], axis=0)
                    sb = np.concatenate([rw_s[wi], rp_s[ri]], axis=0)
                    ib = np.concatenate([rw_i[wi], rp_i[ri]], axis=0)
                    tb = np.concatenate([rw_t[wi], rp_t[ri]], axis=0)
                    wb = np.concatenate([rw_w[wi], rp_w[ri]], axis=0)
                    rl_opt.learning_rate = _lr_at_step(
                        rl_step, max(1, n_rl_steps), 0, args.rlvr_lr, 1e-5
                    )
                    lv, grads = rlvr_loss_and_grad(
                        joint,
                        mx.array(fb),
                        mx.array(mb),
                        mx.array(sb),
                        mx.array(ib),
                        mx.array(tb),
                        mx.array(wb),
                    )
                    grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
                    rl_opt.update(joint, grads)
                    mx.eval(joint.parameters(), rl_opt.state, lv)
                    ep_losses.append(float(lv.item()))
                    rl_step += 1

                val_acc, val_cats = _eval_token_accuracy(
                    joint, va_f, va_m, va_s, va_i, va_t, va_cats
                )
                print(
                    f"RLVR epoch {rep + 1:2d}/{args.rlvr_epochs}: "
                    f"loss={float(np.mean(ep_losses)) if ep_losses else 0.0:.4f} "
                    f"val_acc={val_acc:.4f} {val_cats}"
                )
                best_rl_acc = max(best_rl_acc, val_acc)
                if val_acc >= best_val_acc - 0.003 and val_acc > best_s2_acc:
                    best_s2_acc = val_acc
                    best_s2_enc = _snapshot_weights(joint.encoder)
                    best_s2_dec = _snapshot_weights(joint.decoder)

            joint.encoder.load_weights(best_s2_enc)
            joint.decoder.load_weights(best_s2_dec)
            mx.eval(joint.parameters())
        else:
            print("Stage 2 RLVR skipped (< 20 verified winners collected)")

    _save_joint_pair(joint, args.candidate_dir, quantize_f16=True)
    # Clean copy confirmation & summary
    enc_bytes = (args.candidate_dir / "typed_spec_encoder_v1.safetensors").stat().st_size
    dec_bytes = (args.candidate_dir / "typed_decoder_v2.safetensors").stat().st_size
    print(
        f"Saved candidate hybrid-F16 checkpoints -> {args.candidate_dir} "
        f"(enc={enc_bytes / (1024 * 1024):.2f} MB, dec={dec_bytes / (1024 * 1024):.2f} MB, "
        f"elapsed={time.perf_counter() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
