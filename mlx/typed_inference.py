"""Typed program vocabulary, encoders and checkpoint loading for MLX evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from model import TransformerBlock, gelu_tanh
from vc_mlx import Z_DIM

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

TYPED_VOCAB_SIZE = len(TYPED_VOCAB_NAMES)

TYPED_NAME_TO_ID = {name: i for i, name in enumerate(TYPED_VOCAB_NAMES)}

CAT_TO_SIG: dict[str, int] = {
    "i32_core": 0,
    "typed_i64": 1,
    "typed_f32": 2,
    "memory_i32": 3,
    "loop_i32": 4,
}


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
