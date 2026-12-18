#!/usr/bin/env python3
"""Train multi-token `LatentResampler` + optional Qwen2.5 mid-layer LoRA (`v2.1.0`).

Compares three controlled configurations head-to-head on zero-shot synthesis,
operand-order sensitivity, and semantic disambiguation:
  1. Ablation A: Frozen Qwen2.5-Coder-0.5B-Instruct-4bit `H_12` + `LatentResamplerMLX`
  2. Ablation B: Co-trained Qwen2.5 layers 8..11 LoRA (`r=8, alpha=16`) + `LatentResamplerMLX`
  3. Negative Control: Semantically scrambled prompt-to-behavior training
  4. Raw Text Baseline: Unmodified Qwen2.5-Coder-0.5B-Instruct-4bit KV-cached greedy Python codegen
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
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

from eval_typed_v1 import _check_hidden_cases  # noqa: E402
from model import _flatten_params, gelu_tanh  # noqa: E402
from quantize_f16 import quantize_file_hybrid_f16  # noqa: E402
from train_contextual_adapter import (  # noqa: E402
    QWEN25_DIR_DEFAULT,
    Qwen25CoderExtractor,
    _build_order_contrast_training_rows,
    build_order_sensitivity_suite,
    run_sanity_checks,
)
from train_latent_bridge import (  # noqa: E402
    _load_exclusion_sets,
    _load_training_pools,
    _multi_pos_infonce,
    _rows_from_prompt_latent_bench,
)
from train_typed_v2 import (  # noqa: E402
    CAT_TO_SIG,
    CATEGORIES,
    MAX_TYPED_SIGS,
    TYPED_BOS_ID,
    TYPED_NAME_TO_ID,
    _canonical_behavior_digest,
    encode_typed_pairs_v2_np,
    load_typed_models,
)
from vc_mlx import (  # noqa: E402
    Z_DIM,
    parallel_eval_tasks,
    precompute_typed_teacher,
    save_safetensors,
    update_model_manifest,
    write_clean_json,
)
from vectorcompiler import LatentSession, ManifoldClient  # noqa: E402

RESAMPLER_ARCH = "latent_resampler_v1"
RESAMPLER_D_IN = 896
RESAMPLER_D_MODEL = 256
RESAMPLER_NUM_SLOTS = 8
RESAMPLER_N_LAYERS = 2
RESAMPLER_N_HEADS = 4
RESAMPLER_D_FF = 512
RESAMPLER_MAX_SEQ_LEN = 64

LORA_LAYER_START = 8
LORA_LAYER_END = 12  # layers 8, 9, 10, 11 -> output is H_12
LORA_RANK = 8
LORA_ALPHA = 16.0
LORA_SCALE = LORA_ALPHA / float(LORA_RANK)
LORA_TARGET_PROJS = ("q_proj", "v_proj", "o_proj")

PROMOTION_FLOOR_MIN_SOLVED = 0


def _mha(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    n_heads: int,
    mask: mx.array | None = None,
) -> mx.array:
    d_model = int(q.shape[-1])
    head_dim = d_model // n_heads
    scale = 1.0 / math.sqrt(float(head_dim))
    qh = mx.unflatten(q, -1, (n_heads, head_dim)).transpose(0, 2, 1, 3)
    kh = mx.unflatten(k, -1, (n_heads, head_dim)).transpose(0, 2, 1, 3)
    vh = mx.unflatten(v, -1, (n_heads, head_dim)).transpose(0, 2, 1, 3)
    out = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=scale, mask=mask)
    return mx.flatten(out.transpose(0, 2, 1, 3), -2, -1)


class ResamplerBlockMLX(nn.Module):
    """Cross-attention + slot self-attention + GELU-tanh FFN matching Rust `ResamplerBlock`."""

    def __init__(
        self,
        d_model: int = RESAMPLER_D_MODEL,
        n_heads: int = RESAMPLER_N_HEADS,
        d_ff: int = RESAMPLER_D_FF,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.ln_cross_q = nn.LayerNorm(d_model, eps=1e-5)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_k = nn.Linear(d_model, d_model)
        self.cross_v = nn.Linear(d_model, d_model)
        self.cross_o = nn.Linear(d_model, d_model)

        self.ln_self = nn.LayerNorm(d_model, eps=1e-5)
        self.self_q = nn.Linear(d_model, d_model)
        self.self_k = nn.Linear(d_model, d_model)
        self.self_v = nn.Linear(d_model, d_model)
        self.self_o = nn.Linear(d_model, d_model)

        self.ln_ff = nn.LayerNorm(d_model, eps=1e-5)
        self.ff_up = nn.Linear(d_model, d_ff)
        self.ff_down = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(0.05)

    def __call__(
        self,
        q: mx.array,
        kv: mx.array,
        cross_mask: mx.array | None = None,
        *,
        training: bool = False,
    ) -> mx.array:
        qn = self.ln_cross_q(q)
        c_out = _mha(
            self.cross_q(qn),
            self.cross_k(kv),
            self.cross_v(kv),
            self.n_heads,
            mask=cross_mask,
        )
        q = q + self.cross_o(c_out)

        sn = self.ln_self(q)
        s_out = _mha(
            self.self_q(sn),
            self.self_k(sn),
            self.self_v(sn),
            self.n_heads,
            mask=None,
        )
        q = q + self.self_o(s_out)

        fn = self.ln_ff(q)
        ff = self.ff_down(gelu_tanh(self.ff_up(fn)))
        if training:
            ff = self.drop(ff)
        return q + ff


class LatentResamplerMLX(nn.Module):
    """Exact MLX counterpart of `vc_bridge::LatentResampler` (`latent_resampler_v1`)."""

    def __init__(
        self,
        d_in: int = RESAMPLER_D_IN,
        d_model: int = RESAMPLER_D_MODEL,
        num_slots: int = RESAMPLER_NUM_SLOTS,
        n_layers: int = RESAMPLER_N_LAYERS,
        n_heads: int = RESAMPLER_N_HEADS,
        d_ff: int = RESAMPLER_D_FF,
        max_seq_len: int = RESAMPLER_MAX_SEQ_LEN,
        max_sigs: int = MAX_TYPED_SIGS,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.num_slots = num_slots
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.max_sigs = max_sigs

        self.ln_in = nn.LayerNorm(d_in, eps=1e-5)
        self.in_proj = nn.Linear(d_in, d_model)
        self.pos_emb = mx.random.normal((max_seq_len, d_model)) * 0.02
        self.kv_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.slot_queries = mx.random.normal((num_slots, d_model)) * 0.02
        self.blocks = [ResamplerBlockMLX(d_model, n_heads, d_ff) for _ in range(n_layers)]
        self.parts_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.part_out_proj = nn.Linear(d_model, Z_DIM)
        self.whole_proj = nn.Linear(d_model, Z_DIM)
        self.sig_head = nn.Linear(Z_DIM, max_sigs)

    def __call__(
        self,
        h_seq: mx.array,
        kv_mask: mx.array | None = None,
        *,
        training: bool = False,
    ) -> tuple[mx.array, mx.array, mx.array]:
        b, t, _ = h_seq.shape
        pos = self.pos_emb[:t][None, :, :]
        kv = self.kv_ln(self.in_proj(self.ln_in(h_seq)) + pos)
        cross_mask = None if kv_mask is None else (1.0 - kv_mask)[:, None, None, :] * -1e9
        q = mx.repeat(self.slot_queries[None, :, :], b, axis=0)
        for blk in self.blocks:
            q = blk(q, kv, cross_mask=cross_mask, training=training)
        q_norm = self.parts_ln(q)
        parts = self.part_out_proj(q_norm)
        z_whole = self.whole_proj(mx.mean(q_norm, axis=1))
        sig_logits = self.sig_head(z_whole)
        return z_whole, parts, sig_logits


class LinearLora(nn.Module):
    """Low-rank adapter `(x @ A.T @ B.T) * scale` paired with frozen quantized base projection."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = LORA_RANK) -> None:
        super().__init__()
        self.lora_a = mx.random.normal((rank, in_dim), dtype=mx.float32) * 0.02
        self.lora_b = mx.zeros((out_dim, rank), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return ((x @ self.lora_a.T) @ self.lora_b.T) * LORA_SCALE


class _LayerLoraAdapter(nn.Module):
    """Per-layer LoRA triplet (`q_proj`, `v_proj`, `o_proj`)."""

    def __init__(self, d_model: int, kv_dim: int, rank: int = LORA_RANK) -> None:
        super().__init__()
        self.q_proj = LinearLora(d_model, d_model, rank=rank)
        self.v_proj = LinearLora(d_model, kv_dim, rank=rank)
        self.o_proj = LinearLora(d_model, d_model, rank=rank)


class QwenMidLoraBlocks(nn.Module):
    """Differentiable mid-layer Qwen2.5 block slice carrying LoRA on `q_proj, v_proj, o_proj`.

    Frozen 4-bit base weights remain outside the `nn.Module` parameter tree and are
    passed explicitly at forward time so MLX autograd differentiates only LoRA + Resampler.
    """

    def __init__(
        self,
        extractor: Qwen25CoderExtractor,
        layer_start: int | None = None,
        layer_end: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = extractor.d_model
        self.n_heads = extractor.n_heads
        self.n_kv_heads = extractor.n_kv_heads
        self.head_dim = extractor.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.rms_eps = extractor.rms_eps
        self.scale = extractor.scale
        self.group_size = extractor.group_size
        self.bits = extractor.bits
        self.layer_end = layer_end if layer_end is not None else (extractor.n_layers // 2)
        self.layer_start = layer_start if layer_start is not None else max(0, self.layer_end - 4)

        self.layer_adapters = [
            _LayerLoraAdapter(self.d_model, self.kv_dim)
            for _ in range(self.layer_start, self.layer_end)
        ]

    def _qlinear_frozen(
        self,
        x: mx.array,
        weights: dict[str, mx.array],
        prefix: str,
        *,
        with_bias: bool = False,
    ) -> mx.array:
        y = mx.quantized_matmul(
            x.astype(mx.float16),
            weights[f"{prefix}.weight"],
            weights[f"{prefix}.scales"],
            weights[f"{prefix}.biases"],
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        ).astype(mx.float32)
        if with_bias and f"{prefix}.bias" in weights:
            y = y + weights[f"{prefix}.bias"].astype(mx.float32)
        return y

    def __call__(
        self,
        h_in: mx.array,
        kv_mask: mx.array | None,
        extractor: Qwen25CoderExtractor,
    ) -> mx.array:
        w = extractor.weights
        h = h_in.astype(mx.float32)

        if kv_mask is None:
            attn_mask: Any = "causal"
        else:
            t = int(h_in.shape[1])
            causal = mx.triu(mx.full((t, t), -60000.0, dtype=mx.float32), k=1)[None, None, :, :]
            attn_mask = causal + (1.0 - kv_mask)[:, None, None, :] * -60000.0

        for idx, li in enumerate(range(self.layer_start, self.layer_end)):
            lp = f"model.layers.{li}"
            lor = self.layer_adapters[idx]
            h_norm = mx.fast.rms_norm(
                h, w[f"{lp}.input_layernorm.weight"].astype(mx.float32), self.rms_eps
            )
            q = self._qlinear_frozen(
                h_norm, w, f"{lp}.self_attn.q_proj", with_bias=True
            ) + lor.q_proj(h_norm)
            k = self._qlinear_frozen(h_norm, w, f"{lp}.self_attn.k_proj", with_bias=True)
            v = self._qlinear_frozen(
                h_norm, w, f"{lp}.self_attn.v_proj", with_bias=True
            ) + lor.v_proj(h_norm)

            q = mx.unflatten(q, -1, (self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
            k = mx.unflatten(k, -1, (self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
            v = mx.unflatten(v, -1, (self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)

            q = extractor.rope(q)
            k = extractor.rope(k)
            attn_out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=attn_mask
            )
            attn_out = mx.flatten(attn_out.transpose(0, 2, 1, 3), -2, -1)
            o_delta = self._qlinear_frozen(
                attn_out, w, f"{lp}.self_attn.o_proj", with_bias=False
            ) + lor.o_proj(attn_out)
            h = h + o_delta

            m_norm = mx.fast.rms_norm(
                h, w[f"{lp}.post_attention_layernorm.weight"].astype(mx.float32), self.rms_eps
            )
            gate = nn.silu(self._qlinear_frozen(m_norm, w, f"{lp}.mlp.gate_proj", with_bias=False))
            up = self._qlinear_frozen(m_norm, w, f"{lp}.mlp.up_proj", with_bias=False)
            down = self._qlinear_frozen(gate * up, w, f"{lp}.mlp.down_proj", with_bias=False)
            h = h + down
        return h


def extract_mid_sequences(
    extractor: Qwen25CoderExtractor,
    prompts: list[str],
    *,
    batch_size: int = 32,
    max_seq_len: int = RESAMPLER_MAX_SEQ_LEN,
    layer_start: int | None = None,
    layer_end: int | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract per-prompt variable-length `(H_start, H_mid)` float16 sequences from Qwen2.5."""
    l_end = layer_end if layer_end is not None else (extractor.n_layers // 2)
    l_start = layer_start if layer_start is not None else max(0, l_end - 4)
    h8_list: list[np.ndarray] = []
    h12_list: list[np.ndarray] = []
    w = extractor.weights

    def _run_mid_layers(tok_mx: mx.array, mask_4d: mx.array) -> tuple[mx.array, mx.array]:
        h = extractor._embed_rows(tok_mx)
        h8_batch: mx.array = h
        for li in range(l_end):
            lp = f"model.layers.{li}"
            h_norm = mx.fast.rms_norm(h, w[f"{lp}.input_layernorm.weight"], extractor.rms_eps)
            q = mx.unflatten(
                extractor._qlinear(h_norm, f"{lp}.self_attn.q_proj", with_bias=True),
                -1,
                (extractor.n_heads, extractor.head_dim),
            ).transpose(0, 2, 1, 3)
            k = mx.unflatten(
                extractor._qlinear(h_norm, f"{lp}.self_attn.k_proj", with_bias=True),
                -1,
                (extractor.n_kv_heads, extractor.head_dim),
            ).transpose(0, 2, 1, 3)
            v = mx.unflatten(
                extractor._qlinear(h_norm, f"{lp}.self_attn.v_proj", with_bias=True),
                -1,
                (extractor.n_kv_heads, extractor.head_dim),
            ).transpose(0, 2, 1, 3)
            q = extractor.rope(q)
            k = extractor.rope(k)
            attn_out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=extractor.scale, mask=mask_4d
            )
            attn_out = mx.flatten(attn_out.transpose(0, 2, 1, 3), -2, -1)
            h = h + extractor._qlinear(attn_out, f"{lp}.self_attn.o_proj", with_bias=False)

            m_norm = mx.fast.rms_norm(
                h, w[f"{lp}.post_attention_layernorm.weight"], extractor.rms_eps
            )
            gate = nn.silu(extractor._qlinear(m_norm, f"{lp}.mlp.gate_proj", with_bias=False))
            up = extractor._qlinear(m_norm, f"{lp}.mlp.up_proj", with_bias=False)
            h = h + extractor._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)

            if li == l_start - 1:
                h8_batch = h
        return h8_batch, h

    compiled_mid = mx.compile(_run_mid_layers, shapeless=True)

    for s in range(0, len(prompts), batch_size):
        sub = prompts[s : s + batch_size]
        seqs = [extractor.tok.encode(p)[-max_seq_len:] for p in sub]
        lens = [len(x) for x in seqs]
        max_t = max(lens)
        bsz = len(seqs)
        tok_arr = np.full((bsz, max_t), extractor.tok.pad_id, dtype=np.int32)
        for i, seq in enumerate(seqs):
            tok_arr[i, : len(seq)] = seq

        tok_mx = mx.array(tok_arr, dtype=mx.int32)
        mask_np = np.zeros((bsz, max_t), dtype=np.float16)
        for i, ln in enumerate(lens):
            mask_np[i, :ln] = 1.0
        causal = mx.triu(mx.full((max_t, max_t), -60000.0, dtype=mx.float16), k=1)[None, None, :, :]
        pad_mask = (1.0 - mx.array(mask_np))[:, None, None, :] * -60000.0
        mask_4d = causal + pad_mask

        h8_batch, h12_batch = compiled_mid(tok_mx, mask_4d)
        h8_f16 = h8_batch.astype(mx.float16)
        h12_f16 = h12_batch.astype(mx.float16)
        mx.eval(h8_f16, h12_f16)
        h8_np = np.array(h8_f16, copy=False)
        h12_np = np.array(h12_f16, copy=False)
        for i, ln in enumerate(lens):
            h8_list.append(np.ascontiguousarray(h8_np[i, :ln, :]))
            h12_list.append(np.ascontiguousarray(h12_np[i, :ln, :]))
    return h8_list, h12_list


def _pad_sequence_batch(
    seqs: list[np.ndarray],
    *,
    bucket: bool = True,
) -> tuple[mx.array, mx.array]:
    bsz = len(seqs)
    raw_t = max(int(s.shape[0]) for s in seqs)
    max_t = (32 if raw_t <= 32 else RESAMPLER_MAX_SEQ_LEN) if bucket else raw_t
    d_in = int(seqs[0].shape[1])
    h_pad = np.zeros((bsz, max_t, d_in), dtype=np.float32)
    mask = np.zeros((bsz, max_t), dtype=np.float32)
    for i, s in enumerate(seqs):
        ln = min(int(s.shape[0]), max_t)
        h_pad[i, :ln, :] = s[:ln].astype(np.float32)
        mask[i, :ln] = 1.0
    return mx.array(h_pad, dtype=mx.float32), mx.array(mask, dtype=mx.float32)


def _build_minimal_pair_contrast_corpus(
    extra_prompts: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Build 200+ leak-free counterfactual minimal pairs covering operand order, shifts, compares, and precedence."""
    excl_digests, excl_tokens, excl_prompts, _ = _load_exclusion_sets()
    forbidden = excl_prompts | {p.strip().lower() for p in extra_prompts}

    def _to_i32(v: int) -> int:
        v &= 0xFFFFFFFF
        return v - 0x100000000 if v >= 0x80000000 else v

    def _eval_cases(ptypes: list[str], rtype: str, fn: Any) -> list[dict[str, Any]]:
        if ptypes == ["i32", "i32"]:
            pts = [(11, 3), (-5, 7), (20, 4), (3, -2), (100, 17), (-12, -5), (9, 1), (0, 6)]
            return [{"args": [{"i32": a}, {"i32": b}], "expect": {"i32": fn(a, b)}} for a, b in pts]
        if ptypes == ["i32"]:
            return [
                {"args": [{"i32": x}], "expect": {"i32": fn(x)}}
                for x in (-10, -1, 0, 1, 3, 7, 15, 32)
            ]
        if ptypes == ["i64", "i64"]:
            pts64 = [(9, 4), (-3, 8), (15, -2), (100, 33), (-12, -7), (5, 11), (1, 0), (-1, 2)]
            return [
                {"args": [{"i64": a}, {"i64": b}], "expect": {"i64": fn(a, b)}} for a, b in pts64
            ]
        if ptypes == ["f32", "f32"]:
            pts_f = [(3.0, 2.0), (-4.0, 2.0), (5.0, -2.5), (1.5, 3.0), (6.0, 1.5), (-2.0, -4.0)]
            return [
                {"args": [{"f32": a}, {"f32": b}], "expect": {"f32": fn(a, b)}} for a, b in pts_f
            ]
        return [
            {"args": [{"f32": x}], "expect": {"f32": fn(x)}}
            for x in (-3.5, -1.25, 0.0, 1.5, 2.5, 4.0)
        ]

    def _mk_row(
        cat: str,
        prompt: str,
        ptypes: list[str],
        rtype: str,
        toks: list[str],
        fn: Any,
        beh_id: int,
    ) -> dict[str, Any] | None:
        if prompt.strip().lower() in forbidden:
            return None
        if tuple(toks) in excl_tokens or not all(t in TYPED_NAME_TO_ID for t in toks):
            return None
        cases = _eval_cases(ptypes, rtype, fn)
        sid = CAT_TO_SIG[cat]
        dig = _canonical_behavior_digest(sid, cases)
        if dig in excl_digests:
            return None
        feats, mask = encode_typed_pairs_v2_np(
            len(ptypes), rtype, cases, has_memory=False, has_locals=False
        )
        return {
            "category": cat,
            "sig_id": sid,
            "beh_id": beh_id,
            "digest": dig,
            "prompt": prompt,
            "hint_name": None,
            "tok_names": toks,
            "param_types": ptypes,
            "result_type": rtype,
            "has_memory": False,
            "ids": [TYPED_NAME_TO_ID[t] for t in toks],
            "feats": feats,
            "mask": mask,
        }

    pair_specs: list[
        tuple[
            str,
            list[str],
            str,
            str,
            list[str],
            Any,
            str,
            list[str],
            Any,
        ]
    ] = []

    var_pairs = [("a", "b"), ("x", "y"), ("u", "v")]
    for va, vb in var_pairs:
        for k in (1, 2, 3, 4, 5, 7, 8, 12, 16):
            if k not in (2, 4, 8, 16) or va != "a":
                pair_specs.append(
                    (
                        "i32_core",
                        ["i32", "i32"],
                        "i32",
                        f"Shift 32-bit integer {va} left by {k} and subtract {vb} (({va} << {k}) - {vb}).",
                        [
                            "local_get_0",
                            f"i32_const_{k}",
                            "i32_shl",
                            "local_get_1",
                            "i32_sub",
                            "return",
                        ],
                        lambda a, b, kk=k: _to_i32(((a << kk) & 0xFFFFFFFF) - b),
                        f"Shift 32-bit integer {vb} left by {k} and subtract {va} (({vb} << {k}) - {va}).",
                        [
                            "local_get_1",
                            f"i32_const_{k}",
                            "i32_shl",
                            "local_get_0",
                            "i32_sub",
                            "return",
                        ],
                        lambda a, b, kk=k: _to_i32(((b << kk) & 0xFFFFFFFF) - a),
                    )
                )
            pair_specs.append(
                (
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    f"Shift 32-bit integer {va} arithmetically right by {k} and add {vb} (({va} >> {k}) + {vb}).",
                    [
                        "local_get_0",
                        f"i32_const_{k}",
                        "i32_shr_s",
                        "local_get_1",
                        "i32_add",
                        "return",
                    ],
                    lambda a, b, kk=k: _to_i32((a >> kk) + b),
                    f"Shift 32-bit integer {va} logically right (unsigned) by {k} and add {vb} (({va} >>> {k}) + {vb}).",
                    [
                        "local_get_0",
                        f"i32_const_{k}",
                        "i32_shr_u",
                        "local_get_1",
                        "i32_add",
                        "return",
                    ],
                    lambda a, b, kk=k: _to_i32(((a & 0xFFFFFFFF) >> kk) + b),
                )
            )
            pair_specs.append(
                (
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    f"Arithmetically shift {va} right by {k} and subtract {vb} (({va} >> {k}) - {vb}).",
                    [
                        "local_get_0",
                        f"i32_const_{k}",
                        "i32_shr_s",
                        "local_get_1",
                        "i32_sub",
                        "return",
                    ],
                    lambda a, b, kk=k: _to_i32((a >> kk) - b),
                    f"Arithmetically shift {vb} right by {k} and subtract {va} (({vb} >> {k}) - {va}).",
                    [
                        "local_get_1",
                        f"i32_const_{k}",
                        "i32_shr_s",
                        "local_get_0",
                        "i32_sub",
                        "return",
                    ],
                    lambda a, b, kk=k: _to_i32((b >> kk) - a),
                )
            )
            pair_specs.append(
                (
                    "i32_core",
                    ["i32"],
                    "i32",
                    f"Compute ({va} << {k}) - 1 for signed 32-bit integer {va}.",
                    [
                        "local_get_0",
                        f"i32_const_{k}",
                        "i32_shl",
                        "i32_const_1",
                        "i32_sub",
                        "return",
                    ],
                    lambda x, kk=k: _to_i32(((x << kk) & 0xFFFFFFFF) - 1),
                    f"Compute ({va} - 1) << {k} for signed 32-bit integer {va}.",
                    [
                        "local_get_0",
                        "i32_const_1",
                        "i32_sub",
                        f"i32_const_{k}",
                        "i32_shl",
                        "return",
                    ],
                    lambda x, kk=k: _to_i32(((x - 1) << kk) & 0xFFFFFFFF),
                )
            )
        for c in (2, 3, 4, 5, 7, 8, 12, 16, 31):
            pair_specs.append(
                (
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    f"Subtract {c} from {va} and multiply by {vb} (({va} - {c}) * {vb}).",
                    [
                        "local_get_0",
                        f"i32_const_{c}",
                        "i32_sub",
                        "local_get_1",
                        "i32_mul",
                        "return",
                    ],
                    lambda a, b, cc=c: _to_i32((a - cc) * b),
                    f"Subtract {va} from {c} and multiply by {vb} (({c} - {va}) * {vb}).",
                    [
                        f"i32_const_{c}",
                        "local_get_0",
                        "i32_sub",
                        "local_get_1",
                        "i32_mul",
                        "return",
                    ],
                    lambda a, b, cc=c: _to_i32((cc - a) * b),
                )
            )
            pair_specs.append(
                (
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    f"Bitwise OR {va} with {c} and subtract {vb} (({va} | {c}) - {vb}).",
                    ["local_get_0", f"i32_const_{c}", "i32_or", "local_get_1", "i32_sub", "return"],
                    lambda a, b, cc=c: _to_i32((a | cc) - b),
                    f"Subtract ({va} | {c}) from {vb} ({vb} - ({va} | {c})).",
                    ["local_get_1", "local_get_0", f"i32_const_{c}", "i32_or", "i32_sub", "return"],
                    lambda a, b, cc=c: _to_i32(b - (a | cc)),
                )
            )
            pair_specs.append(
                (
                    "i32_core",
                    ["i32"],
                    "i32",
                    f"Multiply {va} by {c} and add 3 ({va} * {c} + 3).",
                    [
                        "local_get_0",
                        f"i32_const_{c}",
                        "i32_mul",
                        "i32_const_3",
                        "i32_add",
                        "return",
                    ],
                    lambda x, cc=c: _to_i32(x * cc + 3),
                    f"Add 3 to {va} and multiply by {c} (({va} + 3) * {c}).",
                    [
                        "local_get_0",
                        "i32_const_3",
                        "i32_add",
                        f"i32_const_{c}",
                        "i32_mul",
                        "return",
                    ],
                    lambda x, cc=c: _to_i32((x + 3) * cc),
                )
            )
            pair_specs.append(
                (
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    f"Return {c} if {va} < {vb} (signed) else {vb}.",
                    [
                        f"i32_const_{c}",
                        "local_get_1",
                        "local_get_0",
                        "local_get_1",
                        "i32_lt_s",
                        "select",
                        "return",
                    ],
                    lambda a, b, cc=c: _to_i32(cc if a < b else b),
                    f"Return {c} if {va} > {vb} (signed) else {vb}.",
                    [
                        f"i32_const_{c}",
                        "local_get_1",
                        "local_get_0",
                        "local_get_1",
                        "i32_gt_s",
                        "select",
                        "return",
                    ],
                    lambda a, b, cc=c: _to_i32(cc if a > b else b),
                )
            )
            pair_specs.append(
                (
                    "i32_core",
                    ["i32", "i32"],
                    "i32",
                    f"Return max({va}, {vb}) + {c} for signed 32-bit integers.",
                    [
                        "local_get_0",
                        "local_get_1",
                        "local_get_0",
                        "local_get_1",
                        "i32_gt_s",
                        "select",
                        f"i32_const_{c}",
                        "i32_add",
                        "return",
                    ],
                    lambda a, b, cc=c: _to_i32(max(a, b) + cc),
                    f"Return min({va}, {vb}) + {c} for signed 32-bit integers.",
                    [
                        "local_get_0",
                        "local_get_1",
                        "local_get_0",
                        "local_get_1",
                        "i32_lt_s",
                        "select",
                        f"i32_const_{c}",
                        "i32_add",
                        "return",
                    ],
                    lambda a, b, cc=c: _to_i32(min(a, b) + cc),
                )
            )
            pair_specs.append(
                (
                    "typed_i64",
                    ["i64", "i64"],
                    "i64",
                    f"Compute 64-bit integer ({va} - {vb}) ^ {c}.",
                    [
                        "local_get_0",
                        "local_get_1",
                        "i64_sub",
                        f"i64_const_{c}",
                        "i64_xor",
                        "return",
                    ],
                    lambda a, b, cc=c: (a - b) ^ cc,
                    f"Compute 64-bit integer ({vb} - {va}) ^ {c}.",
                    [
                        "local_get_1",
                        "local_get_0",
                        "i64_sub",
                        f"i64_const_{c}",
                        "i64_xor",
                        "return",
                    ],
                    lambda a, b, cc=c: (b - a) ^ cc,
                )
            )
            pair_specs.append(
                (
                    "typed_i64",
                    ["i64", "i64"],
                    "i64",
                    f"Shift 64-bit {va} left by {c} and subtract {vb} (({va} << {c}) - {vb}).",
                    [
                        "local_get_0",
                        f"i64_const_{c}",
                        "i64_shl",
                        "local_get_1",
                        "i64_sub",
                        "return",
                    ],
                    lambda a, b, cc=c: (a << cc) - b,
                    f"Shift 64-bit {vb} left by {c} and subtract {va} (({vb} << {c}) - {va}).",
                    [
                        "local_get_1",
                        f"i64_const_{c}",
                        "i64_shl",
                        "local_get_0",
                        "i64_sub",
                        "return",
                    ],
                    lambda a, b, cc=c: (b << cc) - a,
                )
            )
        for cf, tok_f in ((2.0, "f32_const_2"), (1.0, "f32_const_1"), (0.5, "f32_const_0p5")):
            pair_specs.append(
                (
                    "typed_f32",
                    ["f32", "f32"],
                    "f32",
                    f"Compute IEEE f32 ({va} / {vb}) + {cf}.",
                    ["local_get_0", "local_get_1", "f32_div", tok_f, "f32_add", "return"],
                    lambda a, b, cc=cf: float(
                        np.float32(np.float32(a) / np.float32(b)) + np.float32(cc)
                    ),
                    f"Compute IEEE f32 ({vb} / {va}) + {cf}.",
                    ["local_get_1", "local_get_0", "f32_div", tok_f, "f32_add", "return"],
                    lambda a, b, cc=cf: float(
                        np.float32(np.float32(b) / np.float32(a)) + np.float32(cc)
                    ),
                )
            )
            pair_specs.append(
                (
                    "typed_f32",
                    ["f32"],
                    "f32",
                    f"Compute IEEE f32 negation plus offset (-{va} + {cf}).",
                    ["local_get_0", "f32_neg", tok_f, "f32_add", "return"],
                    lambda x, cc=cf: float(-np.float32(x) + np.float32(cc)),
                    f"Compute IEEE f32 absolute value plus offset (|{va}| + {cf}).",
                    ["local_get_0", "f32_abs", tok_f, "f32_add", "return"],
                    lambda x, cc=cf: float(np.abs(np.float32(x)) + np.float32(cc)),
                )
            )
            pair_specs.append(
                (
                    "typed_f32",
                    ["f32", "f32"],
                    "f32",
                    f"Compute IEEE f32 ({va} - {vb}) * {cf}.",
                    ["local_get_0", "local_get_1", "f32_sub", tok_f, "f32_mul", "return"],
                    lambda a, b, cc=cf: float((np.float32(a) - np.float32(b)) * np.float32(cc)),
                    f"Compute IEEE f32 ({vb} - {va}) * {cf}.",
                    ["local_get_1", "local_get_0", "f32_sub", tok_f, "f32_mul", "return"],
                    lambda a, b, cc=cf: float((np.float32(b) - np.float32(a)) * np.float32(cc)),
                )
            )

    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    pairs_out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_prompts: set[str] = set()
    next_beh = 30_000_000
    for cat, ptypes, rtype, pa, ta, fna, pb, tb, fnb in pair_specs:
        ka = pa.strip().lower()
        kb = pb.strip().lower()
        if ka in seen_prompts or kb in seen_prompts or ka == kb:
            continue
        ra = _mk_row(cat, pa, ptypes, rtype, ta, fna, next_beh + 1)
        rb = _mk_row(cat, pb, ptypes, rtype, tb, fnb, next_beh + 2)
        if ra is None or rb is None:
            continue
        seen_prompts.add(ka)
        seen_prompts.add(kb)
        next_beh += 2
        by_cat[cat].append(ra)
        by_cat[cat].append(rb)
        pairs_out.append((ra, rb))
    return by_cat, pairs_out


def _eval_token_teacher_forced(logits: mx.array, tgt: np.ndarray) -> tuple[int, int]:
    mx.eval(logits)
    preds = np.argmax(np.array(logits), axis=-1)
    valid = tgt != 0
    return int(np.sum((preds == tgt) & valid)), int(np.sum(valid))


def _eval_resampler_grounding(
    resampler: LatentResamplerMLX,
    rows: list[dict[str, Any]],
    seq_map: dict[str, np.ndarray],
    enc: Any,
    dec: Any,
    *,
    lora: QwenMidLoraBlocks | None = None,
    extractor: Qwen25CoderExtractor | None = None,
    teacher_z: np.ndarray | None = None,
    batch_size: int = 64,
) -> dict[str, Any]:
    if not rows:
        return {"n": 0}

    if teacher_z is None:
        t_z_np, _, _ = precompute_typed_teacher(rows, enc, num_slots=RESAMPLER_NUM_SLOTS)
    else:
        t_z_np = teacher_z

    tok_hits = 0
    tok_tot = 0
    sig_hits = 0
    cos_vals: list[float] = []
    l2_vals: list[float] = []
    zn_all: list[np.ndarray] = []
    zt_all: list[np.ndarray] = []
    zn_raw_all: list[np.ndarray] = []
    zt_raw_all: list[np.ndarray] = []
    sigs_all: list[int] = []
    behs_all: list[int] = []

    for s in range(0, len(rows), batch_size):
        sub = rows[s : s + batch_size]
        bsz = len(sub)
        h_seq, kv_mask = _pad_sequence_batch([seq_map[r["prompt"]] for r in sub], bucket=True)
        if lora is not None and extractor is not None:
            h_seq = lora(h_seq, kv_mask, extractor)

        z_pred, parts_pred, sig_logits = resampler(h_seq, kv_mask=kv_mask)
        sigs_np = np.asarray([r["sig_id"] for r in sub], dtype=np.int32)
        sigs_mx = mx.array(sigs_np)
        zt_np = t_z_np[s : s + bsz].astype(np.float32)

        max_len = max(len(r["ids"]) for r in sub)
        inp = np.full((bsz, max_len), 0, dtype=np.int32)
        tgt = np.zeros((bsz, max_len), dtype=np.int32)
        for i, r in enumerate(sub):
            ids = r["ids"]
            inp[i, 0] = TYPED_BOS_ID
            if len(ids) > 1:
                inp[i, 1 : len(ids)] = ids[:-1]
            tgt[i, : len(ids)] = ids

        pmask = mx.ones((bsz, RESAMPLER_NUM_SLOTS), dtype=mx.float32)
        logits = dec.forward_logits(
            z_pred, sigs_mx, mx.array(inp), parts=parts_pred, part_mask=pmask
        )
        th, tt = _eval_token_teacher_forced(logits, tgt)
        tok_hits += th
        tok_tot += tt

        mx.eval(z_pred, sig_logits)
        pred_sigs = np.argmax(np.array(sig_logits.astype(mx.float32), copy=False), axis=-1)
        sig_hits += int(np.sum(pred_sigs == sigs_np))

        zn_np = np.array(z_pred.astype(mx.float32), copy=False)
        zn_norm = zn_np / (np.linalg.norm(zn_np, axis=-1, keepdims=True) + 1e-6)
        zt_norm = zt_np / (np.linalg.norm(zt_np, axis=-1, keepdims=True) + 1e-6)
        cos_vals.extend(np.sum(zn_norm * zt_norm, axis=-1).tolist())
        l2_vals.extend(np.linalg.norm(zn_np - zt_np, axis=-1).tolist())
        zn_all.append(zn_norm)
        zt_all.append(zt_norm)
        zn_raw_all.append(zn_np)
        zt_raw_all.append(zt_np)
        sigs_all.extend(sigs_np.tolist())
        behs_all.extend([int(r["beh_id"]) for r in sub])

    zn_mat = np.concatenate(zn_all, axis=0)
    zt_mat = np.concatenate(zt_all, axis=0)
    zn_raw = np.concatenate(zn_raw_all, axis=0)
    zt_raw = np.concatenate(zt_raw_all, axis=0)
    sigs_arr = np.asarray(sigs_all)
    behs_arr = np.asarray(behs_all)

    rng = np.random.default_rng(7)
    perm = rng.permutation(len(zt_raw))
    rand_l2_mean = float(np.mean(np.linalg.norm(zn_raw - zt_raw[perm], axis=-1)))
    l2_mean = float(np.mean(l2_vals))
    delta_l2_pct = 100.0 * (rand_l2_mean - l2_mean) / max(rand_l2_mean, 1e-6)

    top1_hits = 0
    top5_hits = 0
    ret_total = 0
    for sig_val in np.unique(sigs_arr):
        idxs = np.where(sigs_arr == sig_val)[0]
        if len(idxs) < 2:
            continue
        proto_vecs: list[np.ndarray] = []
        proto_behs: list[int] = []
        seen_b: set[int] = set()
        for idx in idxs:
            b = int(behs_arr[idx])
            if b not in seen_b:
                seen_b.add(b)
                proto_vecs.append(zt_mat[idx])
                proto_behs.append(b)
        if len(proto_behs) < 2:
            continue
        p_mat = np.stack(proto_vecs, axis=0)
        p_behs = np.asarray(proto_behs)
        sims = zn_mat[idxs] @ p_mat.T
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
        "mean_cosine_to_z_beh": round(float(np.mean(cos_vals)), 4),
        "mean_l2_to_z_beh": round(l2_mean, 4),
        "random_baseline_l2": round(rand_l2_mean, 4),
        "delta_l2_vs_random_pct": round(delta_l2_pct, 2),
        "within_category_retrieval_top1": round(top1_hits / max(ret_total, 1), 4),
        "within_category_retrieval_top5": round(top5_hits / max(ret_total, 1), 4),
    }


def _train_resampler_stage(
    *,
    tag: str,
    train_corpus: dict[str, list[dict[str, Any]]],
    train_comp: dict[str, list[dict[str, Any]]],
    val_rows: list[dict[str, Any]],
    bench_rows: list[dict[str, Any]],
    seq_map: dict[str, np.ndarray],
    enc: Any,
    dec: Any,
    epochs: int,
    batch_size: int,
    lr: float,
    init_resampler_weights: list[tuple[str, mx.array]] | None = None,
    lora: QwenMidLoraBlocks | None = None,
    extractor: Qwen25CoderExtractor | None = None,
    contrast_pairs: list[tuple[dict[str, Any], dict[str, Any]]] | None = None,
    d_in: int = RESAMPLER_D_IN,
    use_compile: bool = True,
    scramble_seed: int | None = None,
) -> tuple[
    LatentResamplerMLX, list[tuple[str, mx.array]], list[tuple[str, mx.array]], dict[str, Any]
]:
    mx.random.seed(2100 if scramble_seed is None else 9200)
    resampler = LatentResamplerMLX(d_in=d_in)
    if init_resampler_weights is not None:
        resampler.load_weights(init_resampler_weights)
    mx.eval(resampler.parameters())

    if scramble_seed is not None:
        ctrl_rng = random.Random(scramble_seed)

        def _scr(pool: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
            out: dict[str, list[dict[str, Any]]] = {}
            for c, items in pool.items():
                pr = [it["prompt"] for it in items]
                ctrl_rng.shuffle(pr)
                out[c] = [{**it, "prompt": p} for it, p in zip(items, pr, strict=True)]
            return out

        train_corpus = _scr(train_corpus)
        train_comp = _scr(train_comp)
        contrast_pairs = None

    # Precompute frozen CAFT v2 teacher vectors once per unique row as compact f16 numpy arrays.
    teacher_rows: list[dict[str, Any]] = []
    for pool in (train_corpus, train_comp):
        for lst in pool.values():
            for it in lst:
                it["_t_idx"] = len(teacher_rows)
                teacher_rows.append(it)
    active_pairs = list(contrast_pairs or [])
    for ra, rb in active_pairs:
        ra["_t_idx"] = len(teacher_rows)
        teacher_rows.append(ra)
        rb["_t_idx"] = len(teacher_rows)
        teacher_rows.append(rb)
    t_z_all, t_parts_all, t_pmask_all = precompute_typed_teacher(
        teacher_rows, enc, num_slots=RESAMPLER_NUM_SLOTS
    )
    val_tz, _, _ = precompute_typed_teacher(val_rows, enc, num_slots=RESAMPLER_NUM_SLOTS)
    bench_tz, _, _ = precompute_typed_teacher(bench_rows, enc, num_slots=RESAMPLER_NUM_SLOTS)

    n_per_cat = 1200
    pair_count = 8 if len(active_pairs) >= 8 and batch_size >= 24 else 0
    pair_rows_n = pair_count * 2
    reg_bsz = batch_size - pair_rows_n
    steps_per_epoch = max(1, (n_per_cat * len(CATEGORIES)) // max(reg_bsz, 1))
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
    rng = random.Random(2100 if scramble_seed is None else 9200)

    class _JointWrapper(nn.Module):
        def __init__(self, r: LatentResamplerMLX, l_blk: QwenMidLoraBlocks | None) -> None:
            super().__init__()
            self.resampler = r
            if l_blk is not None:
                self.lora = l_blk

    joint = _JointWrapper(resampler, lora)
    if lora is not None:
        mx.eval(joint.parameters())

    def loss_fn(
        m: _JointWrapper,
        h_seq: mx.array,
        kv_mask: mx.array,
        z_tgt: mx.array,
        parts_tgt: mx.array,
        parts_mask8: mx.array,
        sig_ids: mx.array,
        beh_ids: mx.array,
        inp_toks: mx.array,
        tgt_toks: mx.array,
    ) -> mx.array:
        if hasattr(m, "lora") and extractor is not None:
            h_eff = m.lora(h_seq, kv_mask, extractor)
        else:
            h_eff = h_seq

        z_pred, parts_pred, sig_logits = m.resampler(h_eff, kv_mask=kv_mask, training=True)
        l_mse = mx.mean((z_pred - z_tgt) ** 2)
        zn = z_pred / (mx.sqrt(mx.sum(z_pred * z_pred, axis=-1, keepdims=True)) + 1e-6)
        zt = z_tgt / (mx.sqrt(mx.sum(z_tgt * z_tgt, axis=-1, keepdims=True)) + 1e-6)
        l_cos = 1.0 - mx.mean(mx.sum(zn * zt, axis=-1))

        sim_mat = (zn @ zt.T) / 0.07
        pos_mask = (beh_ids[:, None] == beh_ids[None, :]).astype(mx.float32)
        l_nce_multi = _multi_pos_infonce(sim_mat, pos_mask)
        same_sig_mask = sig_ids[:, None] == sig_ids[None, :]
        l_nce_within = _multi_pos_infonce(mx.where(same_sig_mask, sim_mat, -1e9), pos_mask)

        pm_exp = parts_mask8[:, :, None]
        pm_denom = mx.maximum(mx.sum(pm_exp) * float(Z_DIM), 1.0)
        l_parts_mse = mx.sum(((parts_pred - parts_tgt) ** 2) * pm_exp) / pm_denom
        pn = parts_pred / (mx.sqrt(mx.sum(parts_pred * parts_pred, axis=-1, keepdims=True)) + 1e-6)
        pt = parts_tgt / (mx.sqrt(mx.sum(parts_tgt * parts_tgt, axis=-1, keepdims=True)) + 1e-6)
        l_parts_cos = 1.0 - (
            mx.sum(mx.sum(pn * pt, axis=-1) * parts_mask8) / mx.maximum(mx.sum(parts_mask8), 1.0)
        )
        l_sig = mx.mean(nn.losses.cross_entropy(sig_logits, sig_ids))

        b_cur = h_seq.shape[0]
        dec_pmask = mx.ones((b_cur, RESAMPLER_NUM_SLOTS), dtype=mx.float32)
        logits = dec.forward_logits(
            z_pred, sig_ids, inp_toks, parts=parts_pred, part_mask=dec_pmask
        )
        pad_mask = (tgt_toks != 0).astype(mx.float32)
        l_tok = mx.sum(
            nn.losses.cross_entropy(logits, tgt_toks, reduction="none") * pad_mask
        ) / mx.maximum(mx.sum(pad_mask), 1.0)

        total = (
            0.5 * l_mse
            + 0.5 * l_cos
            + 0.35 * l_nce_multi
            + 0.65 * l_nce_within
            + 0.5 * l_parts_mse
            + 0.35 * l_parts_cos
            + 0.8 * l_sig
            + 2.5 * l_tok
        )
        if pair_rows_n > 0:
            cos_pred_pair = mx.sum(zn[0:pair_rows_n:2] * zn[1:pair_rows_n:2], axis=-1)
            cos_tgt_pair = mx.sum(zt[0:pair_rows_n:2] * zt[1:pair_rows_n:2], axis=-1)
            l_pair_hinge = mx.mean(mx.maximum(0.0, cos_pred_pair - cos_tgt_pair + 0.05))
            dz_p = z_pred[0:pair_rows_n:2] - z_pred[1:pair_rows_n:2]
            dz_t = z_tgt[0:pair_rows_n:2] - z_tgt[1:pair_rows_n:2]
            dz_pn = dz_p / (mx.sqrt(mx.sum(dz_p * dz_p, axis=-1, keepdims=True)) + 1e-6)
            dz_tn = dz_t / (mx.sqrt(mx.sum(dz_t * dz_t, axis=-1, keepdims=True)) + 1e-6)
            l_pair_dir = 1.0 - mx.mean(mx.sum(dz_pn * dz_tn, axis=-1))
            total = total + 0.35 * l_pair_hinge + 0.25 * l_pair_dir
        return total

    val_and_grad = nn.value_and_grad(joint, loss_fn)
    state = [joint.state, opt.state]

    def _eager_step(
        h_seq: mx.array,
        kv_mask: mx.array,
        z_tgt: mx.array,
        parts_tgt: mx.array,
        parts_mask8: mx.array,
        sig_ids: mx.array,
        beh_ids: mx.array,
        inp_toks: mx.array,
        tgt_toks: mx.array,
    ) -> mx.array:
        loss, grads = val_and_grad(
            joint,
            h_seq,
            kv_mask,
            z_tgt,
            parts_tgt,
            parts_mask8,
            sig_ids,
            beh_ids,
            inp_toks,
            tgt_toks,
        )
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        opt.update(joint, grads)
        return loss

    _compiled_step = mx.compile(_eager_step, inputs=state, outputs=state)

    compile_failed = False
    best_val = -1e9
    best_resampler: list[tuple[str, mx.array]] = []
    best_lora: list[tuple[str, mx.array]] = []

    for epoch in range(1, epochs + 1):
        epoch_items: list[dict[str, Any]] = []
        for c in CATEGORIES:
            comp_pool = train_comp.get(c, [])
            corp_pool = train_corpus.get(c, [])
            n_comp = min(len(comp_pool), int(n_per_cat * 0.45)) if comp_pool else 0
            if comp_pool:
                epoch_items.extend(rng.choices(comp_pool, k=n_comp))
            n_corp = n_per_cat - n_comp
            if corp_pool:
                epoch_items.extend(rng.choices(corp_pool, k=max(0, n_corp)))
            elif comp_pool:
                epoch_items.extend(rng.choices(comp_pool, k=max(0, n_corp)))
        rng.shuffle(epoch_items)

        tot_loss = 0.0
        n_batches = 0
        for s in range(0, len(epoch_items), reg_bsz):
            reg_batch = epoch_items[s : s + reg_bsz]
            if len(reg_batch) < reg_bsz:
                continue
            if pair_count > 0:
                pair_rows: list[dict[str, Any]] = []
                for ra, rb in rng.choices(active_pairs, k=pair_count):
                    pair_rows.append(ra)
                    pair_rows.append(rb)
                batch = pair_rows + reg_batch
            else:
                batch = reg_batch
            bsz = len(batch)
            h_seq, kv_mask = _pad_sequence_batch([seq_map[x["prompt"]] for x in batch], bucket=True)
            t_idxs = np.asarray([int(x["_t_idx"]) for x in batch], dtype=np.int64)
            z_tgt = mx.array(t_z_all[t_idxs], dtype=mx.float32)
            parts_tgt = mx.array(t_parts_all[t_idxs], dtype=mx.float32)
            parts_mask8 = mx.array(t_pmask_all[t_idxs], dtype=mx.float32)
            sigs = mx.array([x["sig_id"] for x in batch], dtype=mx.int32)
            behs = mx.array([x["beh_id"] for x in batch], dtype=mx.int32)
            raw_len = max(len(x["ids"]) for x in batch)
            tok_len = 16 if raw_len <= 16 else (32 if raw_len <= 32 else raw_len)
            inp = np.full((bsz, tok_len), 0, dtype=np.int32)
            tgt = np.zeros((bsz, tok_len), dtype=np.int32)
            for i, x in enumerate(batch):
                ids = x["ids"]
                inp[i, 0] = TYPED_BOS_ID
                if len(ids) > 1:
                    inp[i, 1 : len(ids)] = ids[:-1]
                tgt[i, : len(ids)] = ids

            step_args = (
                h_seq,
                kv_mask,
                z_tgt,
                parts_tgt,
                parts_mask8,
                sigs,
                behs,
                mx.array(inp),
                mx.array(tgt),
            )
            try:
                if use_compile and not compile_failed:
                    loss = _compiled_step(*step_args)
                else:
                    loss = _eager_step(*step_args)
            except Exception as exc:
                if use_compile and not compile_failed:
                    print(f"[{tag}] compile fallback to eager ({type(exc).__name__}: {exc})")
                    compile_failed = True
                    loss = _eager_step(*step_args)
                else:
                    raise
            mx.eval(joint.parameters(), opt.state, loss)
            tot_loss += float(loss.item())
            n_batches += 1

        avg_loss = tot_loss / max(n_batches, 1)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            m_val = _eval_resampler_grounding(
                resampler,
                val_rows,
                seq_map,
                enc,
                dec,
                lora=lora,
                extractor=extractor,
                teacher_z=val_tz,
            )
            score = (
                m_val["val_token_acc"]
                + m_val["val_sig_acc"]
                + m_val["mean_cosine_to_z_beh"]
                + 0.5 * m_val["within_category_retrieval_top1"]
            )
            mark = ""
            if score > best_val:
                best_val = score
                r_flat = _flatten_params(resampler.parameters())
                mx.eval(*r_flat.values())
                best_resampler = [(k, mx.array(v)) for k, v in r_flat.items()]
                if lora is not None:
                    l_flat = _flatten_params(lora.parameters())
                    mx.eval(*l_flat.values())
                    best_lora = [(k, mx.array(v)) for k, v in l_flat.items()]
                mark = " [best]"
            print(
                f"[{tag}] ep {epoch:2d}/{epochs}: loss={avg_loss:.4f} "
                f"tok={m_val['val_token_acc']:.4f} sig={m_val['val_sig_acc']:.4f} "
                f"cos={m_val['mean_cosine_to_z_beh']:.4f} "
                f"ret@1={m_val['within_category_retrieval_top1']:.4f} "
                f"dL2={m_val['delta_l2_vs_random_pct']:.1f}%{mark}"
            )

    if best_resampler:
        resampler.load_weights(best_resampler)
        mx.eval(resampler.parameters())
    if lora is not None and best_lora:
        lora.load_weights(best_lora)
        mx.eval(lora.parameters())

    report = {
        "val": _eval_resampler_grounding(
            resampler, val_rows, seq_map, enc, dec, lora=lora, extractor=extractor, teacher_z=val_tz
        ),
        "bench_zero_shot": (
            _eval_resampler_grounding(
                resampler,
                bench_rows,
                seq_map,
                enc,
                dec,
                lora=lora,
                extractor=extractor,
                teacher_z=bench_tz,
            )
            if bench_rows
            else {}
        ),
    }
    return resampler, best_resampler, best_lora, report


def _save_resampler_checkpoint(
    resampler: LatentResamplerMLX,
    path: Path,
    *,
    source_model: str = "Qwen2.5-Coder-0.5B-Instruct-4bit",
    source_layer: str = "layer_12_seq",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "arch": RESAMPLER_ARCH,
        "d_in": str(resampler.d_in),
        "d_model": str(resampler.d_model),
        "num_slots": str(resampler.num_slots),
        "n_layers": str(resampler.n_layers),
        "n_heads": str(resampler.n_heads),
        "d_ff": str(resampler.d_ff),
        "max_seq_len": str(resampler.max_seq_len),
        "max_sigs": str(resampler.max_sigs),
        "source_model": source_model,
        "source_layer": source_layer,
    }
    save_safetensors(_flatten_params(resampler.parameters()), path, metadata=meta, dtype="f32")
    quantize_file_hybrid_f16(path)


def _save_lora_checkpoint(
    lora: QwenMidLoraBlocks,
    path: Path,
    *,
    source_model: str = "Qwen2.5-Coder-0.5B-Instruct-4bit",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "arch": "qwen25_mid_lora_v1",
        "source_model": source_model,
        "layer_start": str(lora.layer_start),
        "layer_end": str(lora.layer_end),
        "rank": str(LORA_RANK),
        "alpha": str(int(LORA_ALPHA)),
        "targets": ",".join(LORA_TARGET_PROJS),
    }
    save_safetensors(_flatten_params(lora.parameters()), path, metadata=meta, dtype="f32")
    quantize_file_hybrid_f16(path)


class _DualEvalClient:
    """Paired binary `LatentSession` + `ManifoldClient` per parallel E2E eval worker."""

    def __init__(self, binary: Path) -> None:
        self._latent = LatentSession(binary=binary)
        self._mcp = ManifoldClient(binary=binary)

    def __enter__(self) -> _DualEvalClient:
        self._latent.__enter__()
        self._mcp.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self._mcp.__exit__(*exc)
        self._latent.__exit__(*exc)


def _eval_manifold_resampler_e2e(
    binary: Path,
    resampler_path: Path,
    seq_map: dict[str, np.ndarray],
    *,
    lora: QwenMidLoraBlocks | None = None,
    extractor: Qwen25CoderExtractor | None = None,
    plb_suite: dict[str, Any],
    order_tasks: list[dict[str, Any]],
    workers: int = 6,
) -> dict[str, Any]:
    zs_tasks = list(plb_suite["zero_shot_tasks"])
    dis_tasks = list(plb_suite["disambiguation_tasks"])
    eval_prompts = sorted(
        {
            str(t["prompt"])
            for t in zs_tasks + order_tasks + dis_tasks
            if str(t["prompt"]) in seq_map
        }
    )
    eff_cache: dict[str, np.ndarray] = {}
    for p in eval_prompts:
        arr = seq_map[p].astype(np.float32)
        if lora is not None and extractor is not None:
            h_mx = mx.array(arr[None, :, :], dtype=mx.float32)
            out = lora(h_mx, None, extractor)[0]
            mx.eval(out)
            arr = np.array(out.astype(mx.float32), copy=False)
        eff_cache[p] = arr.astype(np.float16)

    def _run_effort(effort_mode: str) -> dict[str, Any]:
        def _eval_zs(dc: _DualEvalClient, _i: int, t: dict[str, Any]) -> tuple[bool, bool, float]:
            t0 = time.perf_counter()
            try:
                res = dc._latent.synth(
                    eff_cache[str(t["prompt"])],
                    dtype="f16",
                    adapter_weights=str(resampler_path),
                    param_types=list(t["param_types"]),
                    result_type=str(t["result_type"]),
                    locals=list(t["locals"]) if t.get("locals") else None,
                    memory_pages=t.get("memory_pages"),
                    effort=effort_mode,
                    budget_ms=2000,
                ).get("result")
            except Exception:
                res = {}
            ms = (time.perf_counter() - t0) * 1000.0
            mod = res.get("module") if isinstance(res, dict) else None
            valid = isinstance(mod, dict)
            solved = valid and _check_hidden_cases(dc._mcp, mod, list(t["hidden_cases"]))
            return valid, solved, ms

        def _eval_ord(dc: _DualEvalClient, _i: int, t: dict[str, Any]) -> tuple[bool, bool]:
            try:
                res = dc._latent.synth(
                    eff_cache[str(t["prompt"])],
                    dtype="f16",
                    adapter_weights=str(resampler_path),
                    param_types=list(t["param_types"]),
                    result_type=str(t["result_type"]),
                    effort=effort_mode,
                    budget_ms=2000,
                ).get("result")
            except Exception:
                res = {}
            mod = res.get("module") if isinstance(res, dict) else None
            valid = isinstance(mod, dict)
            solved = valid and _check_hidden_cases(dc._mcp, mod, list(t["hidden_cases"]))
            return valid, solved

        def _eval_dis(dc: _DualEvalClient, _i: int, t: dict[str, Any]) -> bool:
            extra_args: dict[str, Any] = (
                {"effort": "fast"}
                if effort_mode == "fast"
                else {
                    "effort": "thorough",
                    "smc_particles": 24,
                    "pop_size": 32,
                    "max_iters": 6,
                    "seed": 42,
                }
            )
            try:
                res = dc._latent.synth(
                    eff_cache[str(t["prompt"])],
                    dtype="f16",
                    adapter_weights=str(resampler_path),
                    typed_cases=list(t["public_cases"]),
                    param_types=list(t["param_types"]),
                    result_type=str(t["result_type"]),
                    locals=list(t["locals"]) if t.get("locals") else None,
                    memory_pages=t.get("memory_pages"),
                    budget_ms=2000,
                    **extra_args,
                ).get("result")
            except Exception:
                res = {}
            mod = res.get("module") if isinstance(res, dict) else None
            return isinstance(mod, dict) and _check_hidden_cases(
                dc._mcp, mod, list(t["hidden_cases"])
            )

        zs_out = parallel_eval_tasks(
            zs_tasks, _eval_zs, client_factory=lambda: _DualEvalClient(binary), max_workers=workers
        )
        ord_out = parallel_eval_tasks(
            order_tasks,
            _eval_ord,
            client_factory=lambda: _DualEvalClient(binary),
            max_workers=workers,
        )
        dis_out = parallel_eval_tasks(
            dis_tasks,
            _eval_dis,
            client_factory=lambda: _DualEvalClient(binary),
            max_workers=workers,
        )

        zs_valid = sum(1 for v, _, _ in zs_out if v)
        zs_ok = sum(1 for _, ok, _ in zs_out if ok)
        zs_latencies = [ms for _, _, ms in zs_out]
        ord_valid = sum(1 for v, _ in ord_out if v)
        ord_ok = sum(1 for _, ok in ord_out if ok)
        dis_ok = sum(1 for ok in dis_out if ok)

        return {
            "effort": effort_mode,
            "zero_shot_total": len(zs_tasks),
            "zero_shot_valid_wasm": zs_valid,
            "zero_shot_solved": zs_ok,
            "zero_shot_rate": round(zs_ok / max(len(zs_tasks), 1), 4),
            "zero_shot_median_ms": round(
                float(np.median(zs_latencies)) if zs_latencies else 0.0, 2
            ),
            "code_tokens_emitted": 0,
            "order_sensitivity_total": len(order_tasks),
            "order_sensitivity_valid_wasm": ord_valid,
            "order_sensitivity_solved": ord_ok,
            "order_sensitivity_rate": round(ord_ok / max(len(order_tasks), 1), 4),
            "disambiguation_total": len(dis_tasks),
            "disambiguation_solved": dis_ok,
            "disambiguation_rate": round(dis_ok / max(len(dis_tasks), 1), 4),
        }

    fast_rep = _run_effort("fast")
    thorough_rep = _run_effort("thorough")
    return {
        **thorough_rep,
        "fast": fast_rep,
        "thorough": thorough_rep,
    }


def _generate_qwen_python(
    extractor: Qwen25CoderExtractor,
    spec_prompt: str,
    param_types: list[str],
    result_type: str,
    *,
    max_new_tokens: int = 96,
) -> tuple[str, int, float]:
    """KV-cached greedy codegen from unmodified Qwen2.5-Coder-0.5B-Instruct-4bit."""
    sig_params = ", ".join(f"a{i}" for i in range(len(param_types)))
    full_prompt = (
        f"Write a concise Python function `def run({sig_params}):` returning {result_type} "
        f"with no extra prose.\nTask: {spec_prompt}\n```python\ndef run({sig_params}):\n"
    )
    prompt_ids = extractor.tok.encode(full_prompt)
    w = extractor.weights
    rope_base = extractor.rope_theta
    t0 = time.perf_counter()

    kv_cache: list[tuple[mx.array, mx.array]] = []
    # Prefill prompt
    b, t = 1, len(prompt_ids)
    tok_mx = mx.array([prompt_ids], dtype=mx.int32)
    h = extractor._embed_rows(tok_mx)
    causal = mx.triu(mx.full((t, t), -60000.0, dtype=mx.float16), k=1)[None, None, :, :]

    for li in range(extractor.n_layers):
        lp = f"model.layers.{li}"
        h_norm = mx.fast.rms_norm(h, w[f"{lp}.input_layernorm.weight"], extractor.rms_eps)
        q = extractor._qlinear(h_norm, f"{lp}.self_attn.q_proj", with_bias=True)
        k = extractor._qlinear(h_norm, f"{lp}.self_attn.k_proj", with_bias=True)
        v = extractor._qlinear(h_norm, f"{lp}.self_attn.v_proj", with_bias=True)
        q = q.reshape(b, t, extractor.n_heads, extractor.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, extractor.n_kv_heads, extractor.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, extractor.n_kv_heads, extractor.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(
            q, extractor.head_dim, traditional=False, base=rope_base, scale=1.0, offset=0
        )
        k = mx.fast.rope(
            k, extractor.head_dim, traditional=False, base=rope_base, scale=1.0, offset=0
        )
        kv_cache.append((k, v))
        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=extractor.scale, mask=causal)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(b, t, extractor.d_model)
        h = h + extractor._qlinear(attn_out, f"{lp}.self_attn.o_proj", with_bias=False)

        m_norm = mx.fast.rms_norm(h, w[f"{lp}.post_attention_layernorm.weight"], extractor.rms_eps)
        gate = nn.silu(extractor._qlinear(m_norm, f"{lp}.mlp.gate_proj", with_bias=False))
        up = extractor._qlinear(m_norm, f"{lp}.mlp.up_proj", with_bias=False)
        h = h + extractor._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)

    h_last = mx.fast.rms_norm(h[:, -1:, :], w["model.norm.weight"], extractor.rms_eps)
    logits = mx.quantized_matmul(
        h_last.astype(mx.float16),
        w["model.embed_tokens.weight"],
        w["model.embed_tokens.scales"],
        w["model.embed_tokens.biases"],
        transpose=True,
        group_size=extractor.group_size,
        bits=extractor.bits,
    )
    next_id = int(mx.argmax(logits[0, 0]).item())
    gen_ids: list[int] = [next_id]
    gen_text = extractor.tok.decode_token(next_id)
    offset = t
    eos_ids = {extractor.tok.pad_id, 151645, 151643}

    for _ in range(max_new_tokens - 1):
        if next_id in eos_ids or "```" in gen_text:
            break
        cur = mx.array([[next_id]], dtype=mx.int32)
        h = extractor._embed_rows(cur)
        new_cache: list[tuple[mx.array, mx.array]] = []
        for li in range(extractor.n_layers):
            lp = f"model.layers.{li}"
            h_norm = mx.fast.rms_norm(h, w[f"{lp}.input_layernorm.weight"], extractor.rms_eps)
            q = extractor._qlinear(h_norm, f"{lp}.self_attn.q_proj", with_bias=True)
            k = extractor._qlinear(h_norm, f"{lp}.self_attn.k_proj", with_bias=True)
            v = extractor._qlinear(h_norm, f"{lp}.self_attn.v_proj", with_bias=True)
            q = q.reshape(1, 1, extractor.n_heads, extractor.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(1, 1, extractor.n_kv_heads, extractor.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(1, 1, extractor.n_kv_heads, extractor.head_dim).transpose(0, 2, 1, 3)
            q = mx.fast.rope(
                q, extractor.head_dim, traditional=False, base=rope_base, scale=1.0, offset=offset
            )
            k = mx.fast.rope(
                k, extractor.head_dim, traditional=False, base=rope_base, scale=1.0, offset=offset
            )
            pk, pv = kv_cache[li]
            k_cat = mx.concatenate([pk, k], axis=2)
            v_cat = mx.concatenate([pv, v], axis=2)
            new_cache.append((k_cat, v_cat))
            attn_out = mx.fast.scaled_dot_product_attention(
                q, k_cat, v_cat, scale=extractor.scale, mask=None
            )
            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(1, 1, extractor.d_model)
            h = h + extractor._qlinear(attn_out, f"{lp}.self_attn.o_proj", with_bias=False)

            m_norm = mx.fast.rms_norm(
                h, w[f"{lp}.post_attention_layernorm.weight"], extractor.rms_eps
            )
            gate = nn.silu(extractor._qlinear(m_norm, f"{lp}.mlp.gate_proj", with_bias=False))
            up = extractor._qlinear(m_norm, f"{lp}.mlp.up_proj", with_bias=False)
            h = h + extractor._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)

        kv_cache = new_cache
        offset += 1
        h_last = mx.fast.rms_norm(h, w["model.norm.weight"], extractor.rms_eps)
        logits = mx.quantized_matmul(
            h_last.astype(mx.float16),
            w["model.embed_tokens.weight"],
            w["model.embed_tokens.scales"],
            w["model.embed_tokens.biases"],
            transpose=True,
            group_size=extractor.group_size,
            bits=extractor.bits,
        )
        next_id = int(mx.argmax(logits[0, 0]).item())
        gen_ids.append(next_id)
        gen_text += extractor.tok.decode_token(next_id)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    body = gen_text.split("```", 1)[0]
    code = f"def run({sig_params}):\n{body}"
    return code, len(gen_ids), elapsed_ms


def _check_generated_python(code: str, task: dict[str, Any]) -> tuple[bool, bool]:
    """Return `(valid_python, all_hidden_cases_pass)` in an isolated short-timeout subprocess."""
    cases = list(task.get("hidden_cases") or [])
    if task.get("memory_pages") is not None:
        # Plain Python signature does not model Wasm linear memory bytes directly without wrapper.
        try:
            compile(code, "<qwen>", "exec")
            return True, False
        except SyntaxError:
            return False, False

    script = (
        "import json, math, struct, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "ns = {}\n"
        "exec(compile(payload['code'], '<qwen>', 'exec'), ns, ns)\n"
        "fn = ns.get('run')\n"
        "if not callable(fn):\n"
        "    raise RuntimeError('missing run')\n"
        "def to_val(d):\n"
        "    if 'type' in d:\n"
        "        t, v = d['type'], d['value']\n"
        "    else:\n"
        "        t, v = next(iter(d.items()))\n"
        "    return float(v) if t == 'f32' else int(v)\n"
        "ok = True\n"
        "for hc in payload['cases']:\n"
        "    args = [to_val(a) for a in hc['args']]\n"
        "    got = fn(*args)\n"
        "    exp = hc['expect']\n"
        "    if 'type' in exp:\n"
        "        et, ev = exp['type'], exp['value']\n"
        "    else:\n"
        "        et, ev = next(iter(exp.items()))\n"
        "    if et == 'f32':\n"
        "        if not math.isfinite(float(got)) or abs(float(got) - float(ev)) > 1e-4:\n"
        "            ok = False; break\n"
        "    elif et == 'i32':\n"
        "        g = ((int(got) & 0xffffffff) ^ 0x80000000) - 0x80000000\n"
        "        e = int(ev)\n"
        "        if g != e:\n"
        "            ok = False; break\n"
        "    else:\n"
        "        g = ((int(got) & 0xffffffffffffffff) ^ 0x8000000000000000) - 0x8000000000000000\n"
        "        e = int(ev)\n"
        "        if g != e:\n"
        "            ok = False; break\n"
        "print('PASS' if ok else 'FAIL')\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            input=json.dumps({"code": code, "cases": cases}),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return True, False
    out = proc.stdout.strip()
    if proc.returncode == 0 and out in ("PASS", "FAIL"):
        return True, out == "PASS"
    return False, False


def _eval_qwen_text_baseline(
    extractor: Qwen25CoderExtractor,
    plb_suite: dict[str, Any],
    order_tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    zs_tasks = list(plb_suite["zero_shot_tasks"])
    dis_tasks = list(plb_suite["disambiguation_tasks"])

    zs_valid = 0
    zs_ok = 0
    zs_tokens: list[int] = []
    zs_lat: list[float] = []
    for t in zs_tasks:
        code, n_toks, ms = _generate_qwen_python(
            extractor, str(t["prompt"]), list(t["param_types"]), str(t["result_type"])
        )
        valid, passed = _check_generated_python(code, t)
        if valid:
            zs_valid += 1
        if passed:
            zs_ok += 1
        zs_tokens.append(n_toks)
        zs_lat.append(ms)

    ord_valid = 0
    ord_ok = 0
    ord_tokens: list[int] = []
    for t in order_tasks:
        code, n_toks, _ = _generate_qwen_python(
            extractor, str(t["prompt"]), list(t["param_types"]), str(t["result_type"])
        )
        valid, passed = _check_generated_python(code, t)
        if valid:
            ord_valid += 1
        if passed:
            ord_ok += 1
        ord_tokens.append(n_toks)

    dis_ok = 0
    for t in dis_tasks:
        pub_ex = "; ".join(
            f"run({', '.join(str(a['value']) for a in c['args'])}) == {c['expect']['value']}"
            for c in t.get("public_cases", [])
        )
        prompt_with_io = f"{t['prompt']} Examples: {pub_ex}" if pub_ex else str(t["prompt"])
        code, _, _ = _generate_qwen_python(
            extractor, prompt_with_io, list(t["param_types"]), str(t["result_type"])
        )
        _, passed = _check_generated_python(code, t)
        if passed:
            dis_ok += 1

    return {
        "zero_shot_total": len(zs_tasks),
        "zero_shot_valid_python": zs_valid,
        "zero_shot_solved": zs_ok,
        "zero_shot_rate": round(zs_ok / max(len(zs_tasks), 1), 4),
        "zero_shot_median_ms": round(float(np.median(zs_lat)) if zs_lat else 0.0, 2),
        "mean_code_tokens_emitted": round(float(np.mean(zs_tokens)) if zs_tokens else 0.0, 2),
        "order_sensitivity_total": len(order_tasks),
        "order_sensitivity_valid_python": ord_valid,
        "order_sensitivity_solved": ord_ok,
        "order_sensitivity_rate": round(ord_ok / max(len(order_tasks), 1), 4),
        "disambiguation_total": len(dis_tasks),
        "disambiguation_solved": dis_ok,
        "disambiguation_rate": round(dis_ok / max(len(dis_tasks), 1), 4),
    }


def _emit_parity_fixture(
    resampler: LatentResamplerMLX,
    extractor: Qwen25CoderExtractor,
    seq_map: dict[str, np.ndarray],
    out_path: Path,
    *,
    lora: QwenMidLoraBlocks | None = None,
    source_model: str = "Qwen2.5-Coder-0.5B-Instruct-4bit",
    layer_end: int | None = None,
) -> None:
    plb = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    chosen: list[dict[str, Any]] = []
    seen_cats: set[str] = set()
    for t in plb.get("zero_shot_tasks", []):
        c = str(t["category"])
        if c not in seen_cats:
            seen_cats.add(c)
            chosen.append(t)
        if len(chosen) >= 6:
            break

    samples: list[dict[str, Any]] = []
    for t in chosen:
        prompt = str(t["prompt"])
        arr = seq_map[prompt].astype(np.float32)
        h_mx = mx.array(arr[None, :, :], dtype=mx.float32)
        if lora is not None:
            h_mx = lora(h_mx, None, extractor)
            mx.eval(h_mx)
            arr = np.asarray(h_mx[0].tolist(), dtype=np.float32)
        rounded_seq = [[round(float(x), 6) for x in row] for row in arr]
        with mx.stream(mx.cpu):
            z_p, parts_p, sig_l = resampler(mx.array([rounded_seq], dtype=mx.float32), kv_mask=None)
        mx.eval(z_p, parts_p, sig_l)
        sig_vals = np.asarray(sig_l[0].tolist(), dtype=np.float32)
        samples.append(
            {
                "category": str(t["category"]),
                "prompt": prompt,
                "sig_id": int(t["sig_id"]),
                "hidden_states": rounded_seq,
                "predicted_sig_id": int(np.argmax(sig_vals)),
                "sig_logits": [round(float(x), 6) for x in sig_vals],
                "z_whole": [round(float(x), 6) for x in z_p[0].tolist()],
                "parts": [[round(float(x), 6) for x in row] for row in parts_p[0].tolist()],
            }
        )

    l_end = layer_end if layer_end is not None else (extractor.n_layers // 2)
    payload = {
        "schema_version": 1,
        "arch": RESAMPLER_ARCH,
        "source_model": source_model,
        "source_layer": f"layer_{l_end}_lora" if lora is not None else f"layer_{l_end}_seq",
        "d_in": int(resampler.d_in),
        "num_slots": int(resampler.num_slots),
        "samples": samples,
    }
    raw = json.dumps(payload, indent=2) + "\n"
    if re.search(r"/(Users|home)/", raw):
        raise ValueError("Refusing to write parity fixture containing host path")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw, encoding="utf-8")


def main() -> None:
    default_qwen_dir = (
        Path("/tmp/vc-cache/qwen25-coder")
        if Path("/tmp/vc-cache/qwen25-coder").is_dir()
        else QWEN25_DIR_DEFAULT
    )
    parser = argparse.ArgumentParser(
        description="Train LatentResampler + Qwen2.5 mid-layer LoRA (v2.5.0)"
    )
    parser.add_argument("--model-dir", type=Path, default=default_qwen_dir)
    parser.add_argument("--model-name", type=str, default="Qwen2.5-Coder-0.5B-Instruct-4bit")
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "mlx" / "data" / "typed_corpus_v5"
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/vc-cache"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--epochs-a", type=int, default=20)
    parser.add_argument("--epochs-b", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-a", type=float, default=1.2e-3)
    parser.add_argument("--lr-b", type=float, default=4.0e-4)
    parser.add_argument(
        "--npz-out",
        "--save-plb-npz",
        dest="save_plb_npz",
        type=Path,
        default=Path("/tmp/vc-cache/plb-h12.npz"),
    )
    parser.add_argument("--skip-control", action="store_true")
    parser.add_argument("--eval-text-baseline", action="store_true")
    args = parser.parse_args()
    epochs_a = args.epochs if args.epochs is not None else args.epochs_a
    epochs_b = args.epochs if args.epochs is not None else args.epochs_b

    t_start = time.perf_counter()
    print(f"Loading 4-bit Qwen2.5-Coder extractor from {args.model_dir} ({args.model_name})...")
    ext = Qwen25CoderExtractor(args.model_dir)
    d_in = int(ext.d_model)
    layer_end = ext.n_layers // 2
    layer_start = max(0, layer_end - 4)
    print(
        f"Speaker dims: d_model={d_in}, n_layers={ext.n_layers}, mid_slice={layer_start}..{layer_end}"
    )
    sanity = run_sanity_checks(ext)
    centered = sanity.get("order_pair_centered_cosine", {})
    if not (
        float(sanity.get("batch_parity_cosine", 0.0)) >= 0.999
        and float(centered.get("layer_12_last", 1.0)) < float(centered.get("layer_0_mean", 0.0))
    ):
        raise RuntimeError(f"Qwen contextual sanity failed: {sanity}")

    print("Loading frozen CAFT v2 encoder + decoder...")
    enc, dec = load_typed_models(
        ROOT / "models" / "typed_spec_encoder_v1.safetensors",
        ROOT / "models" / "typed_decoder_v2.safetensors",
    )

    print("Loading leak-free training & evaluation pools...")
    plb_suite = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    bench_rows = _rows_from_prompt_latent_bench(enc)
    order_tasks = build_order_sensitivity_suite()

    forbidden_prompts = {str(t["prompt"]).strip().lower() for t in order_tasks} | {
        str(t["prompt"]).strip().lower()
        for k in ("zero_shot_tasks", "disambiguation_tasks")
        for t in plb_suite.get(k, [])
    }

    corpus_by_cat, comp_by_cat, _ = _load_training_pools(args.corpus_dir, max_corpus_per_cat=2500)
    val_rng = random.Random(2101)
    val_rows: list[dict[str, Any]] = []
    train_corpus: dict[str, list[dict[str, Any]]] = {}
    for c in CATEGORIES:
        items = list(corpus_by_cat.get(c, []))
        val_rng.shuffle(items)
        split_n = min(150, max(10, len(items) // 10))
        val_rows.extend(items[:split_n])
        train_corpus[c] = items[split_n:]

    existing_prompts = {
        str(it["prompt"]).strip().lower() for items in train_corpus.values() for it in items
    }
    order_contrast_rows = _build_order_contrast_training_rows(existing_prompts | forbidden_prompts)
    mp_by_cat, contrast_pairs = _build_minimal_pair_contrast_corpus(
        existing_prompts | forbidden_prompts
    )
    train_comp: dict[str, list[dict[str, Any]]] = {}
    for c in CATEGORIES:
        train_comp[c] = (
            list(comp_by_cat.get(c, []))
            + list(order_contrast_rows.get(c, [])) * 4
            + list(mp_by_cat.get(c, [])) * 2
        )

    all_prompts = sorted(
        {str(x["prompt"]) for lst in train_corpus.values() for x in lst}
        | {str(x["prompt"]) for lst in train_comp.values() for x in lst}
        | {str(ra["prompt"]) for ra, _ in contrast_pairs}
        | {str(rb["prompt"]) for _, rb in contrast_pairs}
        | {str(x["prompt"]) for x in val_rows}
        | {str(t["prompt"]) for t in plb_suite["zero_shot_tasks"]}
        | {str(t["prompt"]) for t in plb_suite["disambiguation_tasks"]}
        | {str(t["prompt"]) for t in order_tasks}
    )
    prompt_sig = hashlib.sha256(
        (f"{args.model_dir.name}:{len(all_prompts)}\n" + "\n".join(all_prompts)).encode("utf-8")
    ).hexdigest()[:16]
    seq_cache_path = args.cache_dir / f"seq_{prompt_sig}_l{layer_start}_{layer_end}_d{d_in}.npz"
    t_ext0 = time.perf_counter()
    if seq_cache_path.is_file():
        print(
            f"Loading cached H_{layer_start} + H_{layer_end} sequences for {len(all_prompts)} prompts from {seq_cache_path}..."
        )
        with np.load(seq_cache_path) as data:
            h8_list = [data[f"h8_{i}"] for i in range(len(all_prompts))]
            h12_list = [data[f"h12_{i}"] for i in range(len(all_prompts))]
    else:
        print(
            f"Extracting variable-length H_{layer_start} + H_{layer_end} sequences for {len(all_prompts)} unique prompts..."
        )
        h8_list, h12_list = extract_mid_sequences(
            ext,
            all_prompts,
            batch_size=32,
            layer_start=layer_start,
            layer_end=layer_end,
        )
        seq_cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_payload: dict[str, np.ndarray] = {}
        for i, (h8_arr, h12_arr) in enumerate(zip(h8_list, h12_list, strict=True)):
            cache_payload[f"h8_{i}"] = h8_arr.astype(np.float16)
            cache_payload[f"h12_{i}"] = h12_arr.astype(np.float16)
        np.savez(seq_cache_path, **cache_payload)
    h8_map = dict(zip(all_prompts, h8_list, strict=True))
    h12_map = dict(zip(all_prompts, h12_list, strict=True))
    mean_seq_len = float(np.mean([arr.shape[0] for arr in h12_list]))
    print(
        f"Ready {len(all_prompts)} sequences ({len(contrast_pairs)} minimal pairs) in "
        f"{time.perf_counter() - t_ext0:.2f}s (mean tokens={mean_seq_len:.1f})"
    )

    # Verify QwenMidLoraBlocks exactness at zero-init B=0 against cached H_mid
    lora_check = QwenMidLoraBlocks(ext, layer_start=layer_start, layer_end=layer_end)
    mx.eval(lora_check.parameters())
    sample_prompts = [str(plb_suite["zero_shot_tasks"][i]["prompt"]) for i in range(4)]
    h8_pad, m_pad = _pad_sequence_batch([h8_map[p] for p in sample_prompts])
    h12_pad, _ = _pad_sequence_batch([h12_map[p] for p in sample_prompts])
    h12_re = lora_check(h8_pad, m_pad, ext)
    mx.eval(h12_re)
    m3 = m_pad[:, :, None]
    re_mean = float((mx.sum(mx.abs(h12_re - h12_pad) * m3) / (mx.sum(m3) * float(d_in))).item())
    a_m = h12_re * m3
    b_m = h12_pad * m3
    re_cos = float(
        (
            mx.sum(a_m * b_m) / (mx.sqrt(mx.sum(a_m * a_m)) * mx.sqrt(mx.sum(b_m * b_m)) + 1e-6)
        ).item()
    )
    print(
        f"QwenMidLoraBlocks zero-init forward parity vs cached H_{layer_end}: "
        f"mean_diff={re_mean:.6f}, cos={re_cos:.6f}"
    )
    if re_cos < 0.998 or re_mean > 0.01:
        raise RuntimeError(
            f"QwenMidLoraBlocks mismatch vs cached H_{layer_end}: mean={re_mean}, cos={re_cos}"
        )

    # Ablation A: Frozen LLM H_mid + LatentResamplerMLX
    tmp_dir = Path("/tmp/vc-v250-models")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    path_a = tmp_dir / "resampler_ablation_a.safetensors"
    print(f"\n=== Ablation A: Frozen Qwen2.5 H_{layer_end} + LatentResampler ===")
    res_a, w_res_a, _, rep_a = _train_resampler_stage(
        tag=f"Ablation-A(Frozen-H{layer_end})",
        train_corpus=train_corpus,
        train_comp=train_comp,
        val_rows=val_rows,
        bench_rows=bench_rows,
        seq_map=h12_map,
        enc=enc,
        dec=dec,
        epochs=epochs_a,
        batch_size=args.batch_size,
        lr=args.lr_a,
        contrast_pairs=contrast_pairs,
        d_in=d_in,
    )
    _save_resampler_checkpoint(
        res_a, path_a, source_model=args.model_name, source_layer=f"layer_{layer_end}_seq"
    )
    e2e_a = _eval_manifold_resampler_e2e(
        args.binary, path_a, h12_map, plb_suite=plb_suite, order_tasks=order_tasks
    )
    rep_a["end_to_end"] = e2e_a
    print(f"Ablation A E2E: {e2e_a}")

    # Ablation B: Co-Trained Qwen2.5 mid layers LoRA + LatentResamplerMLX
    path_b = tmp_dir / "resampler_ablation_b.safetensors"
    lora_b = QwenMidLoraBlocks(ext, layer_start=layer_start, layer_end=layer_end)
    mx.eval(lora_b.parameters())
    print(
        f"\n=== Ablation B: Co-Trained Qwen Layers {layer_start}..{layer_end - 1} LoRA + LatentResampler ==="
    )
    res_b, _, w_lora_b, rep_b = _train_resampler_stage(
        tag=f"Ablation-B(LoRA-H{layer_start}->H{layer_end})",
        train_corpus=train_corpus,
        train_comp=train_comp,
        val_rows=val_rows,
        bench_rows=bench_rows,
        seq_map=h8_map,
        enc=enc,
        dec=dec,
        epochs=epochs_b,
        batch_size=args.batch_size,
        lr=args.lr_b,
        init_resampler_weights=w_res_a,
        lora=lora_b,
        extractor=ext,
        contrast_pairs=contrast_pairs,
        d_in=d_in,
    )
    _save_resampler_checkpoint(
        res_b, path_b, source_model=args.model_name, source_layer=f"layer_{layer_end}_lora"
    )
    e2e_b = _eval_manifold_resampler_e2e(
        args.binary,
        path_b,
        h8_map,
        lora=lora_b,
        extractor=ext,
        plb_suite=plb_suite,
        order_tasks=order_tasks,
    )
    rep_b["end_to_end"] = e2e_b
    print(f"Ablation B E2E: {e2e_b}")

    # Negative Control: Scrambled prompt->behavior labels
    if args.skip_control:
        rep_scr: dict[str, Any] = {"val": {"skipped": True}}
    else:
        print("\n=== Negative Control: Scrambled Semantics (10 epochs) ===")
        _, _, _, rep_scr = _train_resampler_stage(
            tag="Control-Scrambled",
            train_corpus=train_corpus,
            train_comp=train_comp,
            val_rows=val_rows,
            bench_rows=[],
            seq_map=h12_map,
            enc=enc,
            dec=dec,
            epochs=10,
            batch_size=args.batch_size,
            lr=args.lr_a,
            d_in=d_in,
            scramble_seed=777,
        )
        print(f"Scrambled Control val: {rep_scr['val']}")

    # Raw Qwen2.5-Coder-0.5B-Instruct-4bit Text Generation Baseline
    if args.eval_text_baseline:
        print("\n=== Baseline: Raw Qwen2.5-Coder Text Generation (up to 96 tokens) ===")
        text_baseline = _eval_qwen_text_baseline(ext, plb_suite, order_tasks)
    else:
        v1_report = ROOT / "benchmarks" / "results" / "latent_channel_v1_results.json"
        if v1_report.is_file():
            text_baseline = json.loads(v1_report.read_text(encoding="utf-8"))["qwen_text_baseline"]
        else:
            text_baseline = _eval_qwen_text_baseline(ext, plb_suite, order_tasks)
    print(f"Raw Qwen Text Baseline: {text_baseline}")

    # Select winning configuration cleanly without leaking benchmarks into training
    score_a = (
        int(e2e_a["zero_shot_solved"]),
        int(e2e_a["order_sensitivity_solved"]),
        int(e2e_a["disambiguation_solved"]),
        float(rep_a["val"].get("val_token_acc", 0.0)),
    )
    score_b = (
        int(e2e_b["zero_shot_solved"]),
        int(e2e_b["order_sensitivity_solved"]),
        int(e2e_b["disambiguation_solved"]),
        float(rep_b["val"].get("val_token_acc", 0.0)),
    )
    winner_name = (
        "ablation_b_lora_resampler" if score_b > score_a else "ablation_a_frozen_resampler"
    )
    winner_resampler = res_b if score_b > score_a else res_a
    winner_lora = lora_b if score_b > score_a else None
    winner_seq_map = h8_map if score_b > score_a else h12_map
    winner_e2e = e2e_b if score_b > score_a else e2e_a

    # Strict non-regression promotion gate vs v2.3.0 baseline (20/40 ZS, 6/20 Order, 8/10 Disambig)
    cand_zs = int(winner_e2e["zero_shot_solved"])
    cand_ord = int(winner_e2e["order_sensitivity_solved"])
    cand_dis = int(winner_e2e["disambiguation_solved"])
    promote = (cand_zs >= 20) and (cand_dis >= 8) and ((cand_zs + cand_ord) > (20 + 6))

    cand_resampler_path = tmp_dir / "candidate_resampler_v1.safetensors"
    cand_lora_path = tmp_dir / "candidate_lora_v1.safetensors"
    _save_resampler_checkpoint(
        winner_resampler,
        cand_resampler_path,
        source_model=args.model_name,
        source_layer=f"layer_{layer_end}_lora"
        if winner_lora is not None
        else f"layer_{layer_end}_seq",
    )
    if winner_lora is not None:
        _save_lora_checkpoint(winner_lora, cand_lora_path, source_model=args.model_name)
    elif cand_lora_path.exists():
        cand_lora_path.unlink()

    resampler_out = ROOT / "models" / "latent_resampler_v1.safetensors"
    lora_out = ROOT / "models" / "qwen25_latent_lora_v1.safetensors"
    lora_param_count = sum(int(v.size) for _, v in w_lora_b)

    if promote:
        shutil.copyfile(cand_resampler_path, resampler_out)
        reloaded_w = mx.load(str(resampler_out))
        winner_resampler.load_weights([(k, v.astype(mx.float32)) for k, v in reloaded_w.items()])
        mx.eval(winner_resampler.parameters())

        if winner_lora is not None:
            shutil.copyfile(cand_lora_path, lora_out)
            reloaded_lora = mx.load(str(lora_out))
            winner_lora.load_weights([(k, v.astype(mx.float32)) for k, v in reloaded_lora.items()])
            mx.eval(winner_lora.parameters())
        elif lora_out.exists():
            lora_out.unlink()

        fixture_path = ROOT / "benchmarks" / "fixtures" / "latent_resampler_parity_v1.json"
        _emit_parity_fixture(
            winner_resampler,
            ext,
            winner_seq_map,
            fixture_path,
            lora=winner_lora,
            source_model=args.model_name,
            layer_end=layer_end,
        )
        update_model_manifest(ROOT)

        npz_payload: dict[str, np.ndarray] = {}
        for idx, t in enumerate(plb_suite["zero_shot_tasks"]):
            p = str(t["prompt"])
            arr = winner_seq_map[p].astype(np.float32)
            if winner_lora is not None:
                h_mx = mx.array(arr[None, :, :], dtype=mx.float32)
                out = winner_lora(h_mx, None, ext)[0].astype(mx.float16)
                mx.eval(out)
                arr = np.array(out, copy=False)
            else:
                arr = arr.astype(np.float16)
            npz_payload[f"zs_{idx}"] = arr
        args.save_plb_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_plb_npz, **npz_payload)

        results_doc = {
            "schema_version": 1,
            "arch": RESAMPLER_ARCH,
            "source_model": args.model_name,
            "d_in": d_in,
            "layer_range": [layer_start, layer_end],
            "winner": winner_name,
            "promoted": True,
            "promoted_resampler": "models/latent_resampler_v1.safetensors",
            "promoted_lora": "models/qwen25_latent_lora_v1.safetensors"
            if winner_lora is not None
            else None,
            "lora_params": lora_param_count,
            "sanity_checks": sanity,
            "dataset": {
                "unique_prompts": len(all_prompts),
                "contrast_pairs": len(contrast_pairs),
                "mean_seq_tokens": round(mean_seq_len, 2),
                "val_rows": len(val_rows),
                "zero_shot_bench": len(bench_rows),
                "order_sensitivity": len(order_tasks),
            },
            "ablation_a_frozen_h12": rep_a,
            "ablation_b_lora_h8_to_h12": rep_b,
            "scrambled_control": rep_scr["val"],
            "qwen_text_baseline": text_baseline,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        results_path = ROOT / "benchmarks" / "results" / "latent_channel_v1_results.json"
        print(
            f"\nPromoted winner `{winner_name}` ({cand_zs}/40 ZS, {cand_ord}/20 Ord, {cand_dis}/10 Disambig) -> {resampler_out}"
        )
        print(f"Parity fixture -> {fixture_path}")
    else:
        # Guard against loading an incompatible-dimension promoted LoRA (e.g. 0.5B 896-d vs 1.5B 1536-d).
        promoted_lora: QwenMidLoraBlocks | None = None
        if lora_out.is_file():
            reloaded_lora = mx.load(str(lora_out))
            probe_w = reloaded_lora.get("layer_adapters.0.q_proj.lora_a")
            if probe_w is not None and int(probe_w.shape[1]) == d_in:
                promoted_lora = QwenMidLoraBlocks(ext, layer_start=layer_start, layer_end=layer_end)
                promoted_lora.load_weights(
                    [(k, v.astype(mx.float32)) for k, v in reloaded_lora.items()]
                )
                mx.eval(promoted_lora.parameters())
        npz_payload = {}
        for idx, t in enumerate(plb_suite["zero_shot_tasks"]):
            p = str(t["prompt"])
            if promoted_lora is not None:
                arr = h8_map[p].astype(np.float32)
                h_mx = mx.array(arr[None, :, :], dtype=mx.float32)
                out = promoted_lora(h_mx, None, ext)[0].astype(mx.float16)
                mx.eval(out)
                arr_f16 = np.array(out, copy=False)
            else:
                arr_f16 = h12_map[p].astype(np.float16)
            npz_payload[f"zs_{idx}"] = arr_f16
        args.save_plb_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_plb_npz, **npz_payload)

        results_doc = {
            "schema_version": 1,
            "arch": RESAMPLER_ARCH,
            "source_model": args.model_name,
            "d_in": d_in,
            "layer_range": [layer_start, layer_end],
            "winner": winner_name,
            "promoted": False,
            "retained_resampler": "models/latent_resampler_v1.safetensors",
            "retained_lora": "models/qwen25_latent_lora_v1.safetensors",
            "baseline_v230": {
                "zero_shot_solved": 20,
                "order_sensitivity_solved": 6,
                "disambiguation_solved": 8,
            },
            "lora_params": lora_param_count,
            "sanity_checks": sanity,
            "dataset": {
                "unique_prompts": len(all_prompts),
                "contrast_pairs": len(contrast_pairs),
                "mean_seq_tokens": round(mean_seq_len, 2),
                "val_rows": len(val_rows),
                "zero_shot_bench": len(bench_rows),
                "order_sensitivity": len(order_tasks),
            },
            "ablation_a_frozen_h12": rep_a,
            "ablation_b_lora_h8_to_h12": rep_b,
            "scrambled_control": rep_scr["val"],
            "qwen_text_baseline": text_baseline,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        report_name = (
            "latent_channel_v300_15b_ablation.json"
            if d_in != 896
            else "latent_channel_v250_ablation.json"
        )
        results_path = ROOT / "benchmarks" / "results" / report_name
        print(
            f"\nGate rejected candidate `{winner_name}` ({cand_zs}/40 ZS, {cand_ord}/20 Ord, {cand_dis}/10 Disambig); "
            f"retained promoted {resampler_out} (20/40 ZS)."
        )

    write_clean_json(results_path, results_doc)

    print(f"Saved PromptLatentBench H_12 cache -> {args.save_plb_npz}")
    print(f"Report -> {results_path}")


if __name__ == "__main__":
    main()
