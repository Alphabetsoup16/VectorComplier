#!/usr/bin/env python3
"""Train Direct Cross-Attention Latent Wasm Decoder (`direct_latent_decoder_v1`) on MLX.

Breaks the single-vector `256`-d bottleneck by attending directly over variable-length
`Qwen2.5-Coder-1.5B-Instruct-4bit` layer-14 residual streams (`T x 1536`) into
stack/type-masked WebAssembly token sequences (`vocab_size = 97`).

Stages:
  1. Stage 1 (`20` ep, frozen `H_14`, `lr=8e-4`, `mx.compile`): trains `DirectLatentWasmDecoderMLX`.
  2. Stage 2 (`15` ep, `lr=3e-4`, `mx.compile`): co-trains `QwenMidLoraBlocks` (`layers 10..14`)
     jointly with `DirectLatentWasmDecoderMLX`.
  3. End-to-End Evaluation & Promotion Gate: evaluates both stages through the compiled Rust
     `manifold` binary (`LatentSession` + `PromptLatentBench_v1` + `OrderSensitivity`).
     Promotes `models/direct_latent_decoder_v1.safetensors` (+ LoRA) strictly when
     `cand_zs > 15` and `cand_ord > 8`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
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

from model import _flatten_params, gelu_tanh  # noqa: E402
from quantize_f16 import quantize_file_hybrid_f16  # noqa: E402
from train_contextual_adapter import (  # noqa: E402
    Qwen25CoderExtractor,
    _build_order_contrast_training_rows,
    build_order_sensitivity_suite,
    run_sanity_checks,
)
from train_latent_bridge import _load_exclusion_sets, _load_training_pools  # noqa: E402
from train_latent_channel import (  # noqa: E402
    LORA_ALPHA,
    LORA_RANK,
    LORA_TARGET_PROJS,
    QwenMidLoraBlocks,
    _build_minimal_pair_contrast_corpus,
    _eval_manifold_resampler_e2e,
    _pad_sequence_batch,
    _save_lora_checkpoint,
    extract_mid_sequences,
)
from train_typed_v2 import (  # noqa: E402
    CAT_TO_SIG,
    CATEGORIES,
    MAX_TYPED_SIGS,
    TYPED_BOS_ID,
    TYPED_NAME_TO_ID,
    TYPED_VOCAB_SIZE,
)
from vc_mlx import (  # noqa: E402
    load_packed_sequence_cache,
    save_packed_sequence_cache,
    save_safetensors,
    write_clean_json,
)

DIRECT_ARCH = "direct_latent_decoder_v1"
DIRECT_D_IN = 1536
DIRECT_D_MODEL = 320
DIRECT_N_LAYERS = 6
DIRECT_N_HEADS = 8
DIRECT_D_FF = 1024
DIRECT_MAX_SEQ_LEN = 48
DIRECT_MAX_ENC_LEN = 64
DIRECT_MAX_SIGS = MAX_TYPED_SIGS

DEFAULT_15B_DIR = Path("/tmp/vc-cache/qwen25-coder-1.5b")
BASELINE_15B_ZS = 15
BASELINE_15B_ORD = 8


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


class DirectDecoderBlockMLX(nn.Module):
    """Decoder block aligned 1:1 with `vc_bridge::direct_decoder::DirectDecoderBlock`."""

    def __init__(
        self,
        d_model: int = DIRECT_D_MODEL,
        n_heads: int = DIRECT_N_HEADS,
        d_ff: int = DIRECT_D_FF,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.self_qkv = nn.Linear(d_model, 3 * d_model)
        self.self_out = nn.Linear(d_model, d_model)
        self.ln_cross = nn.LayerNorm(d_model, eps=1e-5)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, 2 * d_model)
        self.cross_out = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def __call__(
        self,
        x: mx.array,
        kv_mem: mx.array,
        causal_mask: mx.array,
        cross_mask: mx.array | None,
        *,
        training: bool = False,
    ) -> mx.array:
        d = x.shape[-1]
        qkv = self.self_qkv(self.ln1(x))
        q, k, v = qkv[:, :, :d], qkv[:, :, d : 2 * d], qkv[:, :, 2 * d :]
        x = x + self.self_out(_mha(q, k, v, self.n_heads, mask=causal_mask))

        cq = self.cross_q(self.ln_cross(x))
        ckv = self.cross_kv(kv_mem)
        ck, cv = ckv[:, :, :d], ckv[:, :, d:]
        x = x + self.cross_out(_mha(cq, ck, cv, self.n_heads, mask=cross_mask))

        ff = self.fc2(gelu_tanh(self.fc1(self.ln2(x))))
        if training:
            ff = self.drop(ff)
        return x + ff


class DirectLatentWasmDecoderMLX(nn.Module):
    """Exact MLX counterpart of `vc_bridge::DirectLatentWasmDecoder` (`direct_latent_decoder_v1`)."""

    def __init__(
        self,
        *,
        d_in: int = DIRECT_D_IN,
        d_model: int = DIRECT_D_MODEL,
        n_layers: int = DIRECT_N_LAYERS,
        n_heads: int = DIRECT_N_HEADS,
        d_ff: int = DIRECT_D_FF,
        vocab_size: int = TYPED_VOCAB_SIZE,
        max_seq_len: int = DIRECT_MAX_SEQ_LEN,
        max_enc_len: int = DIRECT_MAX_ENC_LEN,
        max_sigs: int = DIRECT_MAX_SIGS,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.max_enc_len = max_enc_len
        self.max_sigs = max_sigs

        self.ln_in = nn.LayerNorm(d_in, eps=1e-5)
        self.in_proj = nn.Linear(d_in, d_model)
        # Note: NO `.weight` suffix — matches `enc_pos_emb` tensor name in Rust!
        self.enc_pos_emb = mx.random.normal((max_enc_len, d_model)) * 0.02
        self.kv_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.sig_head = nn.Linear(d_model, max_sigs)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.dec_pos_emb = nn.Embedding(max_seq_len + 1, d_model)
        self.sig_emb = nn.Embedding(max_sigs, d_model)
        self.blocks = [
            DirectDecoderBlockMLX(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_layers)
        ]
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def encode_memory(
        self,
        h_seq: mx.array,
        kv_mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        t_enc = int(h_seq.shape[1])
        if t_enc > self.max_enc_len:
            h_seq = h_seq[:, -self.max_enc_len :, :]
            if kv_mask is not None:
                kv_mask = kv_mask[:, -self.max_enc_len :]
            t_enc = self.max_enc_len

        enc_h = self.kv_ln(self.in_proj(self.ln_in(h_seq)) + self.enc_pos_emb[:t_enc][None, :, :])
        if kv_mask is not None:
            m = kv_mask[:, :, None]
            mean_kv = mx.sum(enc_h * m, axis=1) / mx.maximum(mx.sum(m, axis=1), 1.0)
            cross_mask = (1.0 - kv_mask)[:, None, None, :] * -1e9
        else:
            mean_kv = mx.mean(enc_h, axis=1)
            cross_mask = None
        sig_logits = self.sig_head(mean_kv)
        return enc_h, sig_logits, cross_mask

    def decode_with_memory(
        self,
        enc_h: mx.array,
        cross_mask: mx.array | None,
        sig_ids: mx.array,
        inp_toks: mx.array,
        *,
        training: bool = False,
    ) -> mx.array:
        l_seq = int(inp_toks.shape[1])
        pos_ids = mx.arange(1 + l_seq, dtype=mx.int32)
        prefix = self.sig_emb(sig_ids)[:, None, :]
        tok_e = self.tok_emb(inp_toks)
        x = mx.concatenate([prefix, tok_e], axis=1) + self.dec_pos_emb(pos_ids)[None, :, :]
        for blk in self.blocks:
            x = blk(x, enc_h, "causal", cross_mask, training=training)
        return self.lm_head(self.ln_f(x[:, 1:, :]))

    def __call__(
        self,
        h_seq: mx.array,
        kv_mask: mx.array | None,
        sig_ids: mx.array,
        inp_toks: mx.array,
        *,
        training: bool = False,
    ) -> tuple[mx.array, mx.array]:
        enc_h, sig_logits, cross_mask = self.encode_memory(h_seq, kv_mask)
        tok_logits = self.decode_with_memory(
            enc_h, cross_mask, sig_ids, inp_toks, training=training
        )
        return tok_logits, sig_logits

    def first_step_logits(self, h_seq: mx.array, sig_id: int | None = None) -> tuple[mx.array, int]:
        enc_h, sig_logits, cross_mask = self.encode_memory(h_seq, None)
        if sig_id is None:
            sig_id = int(mx.argmax(sig_logits[0]).item())
        sid_mx = mx.array([sig_id], dtype=mx.int32)
        bos_mx = mx.array([[TYPED_BOS_ID]], dtype=mx.int32)
        tok_logits = self.decode_with_memory(enc_h, cross_mask, sid_mx, bos_mx, training=False)
        return tok_logits[0, 0, :], sig_id


def _verify_batched_parity(dec: DirectLatentWasmDecoderMLX, d_in: int) -> None:
    rng = np.random.default_rng(1337)
    s0 = rng.normal(0.0, 0.3, size=(7, d_in)).astype(np.float32)
    s1 = rng.normal(0.0, 0.3, size=(12, d_in)).astype(np.float32)
    with mx.stream(mx.cpu):
        l0_single, sig0 = dec.first_step_logits(mx.array(s0[None, :, :]), sig_id=0)
        h_pad, m_pad = _pad_sequence_batch([s0, s1], bucket=False)
        tok_b, _ = dec(
            h_pad,
            m_pad,
            mx.array([sig0, 0], dtype=mx.int32),
            mx.array([[TYPED_BOS_ID], [TYPED_BOS_ID]], dtype=mx.int32),
            training=False,
        )
        mx.eval(l0_single, tok_b)
        diff = float(mx.max(mx.abs(l0_single - tok_b[0, 0, :])).item())
    if diff >= 1e-4:
        raise RuntimeError(f"Batched vs unbatched MLX direct decoder parity failed: diff={diff}")
    print(f"MLX batched-vs-unbatched initial parity check passed: max_abs_diff={diff:.2e}")


def _save_direct_checkpoint(
    dec: DirectLatentWasmDecoderMLX,
    path: Path,
    *,
    source_model: str,
    source_layer: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "arch": DIRECT_ARCH,
        "d_in": str(dec.d_in),
        "d_model": str(dec.d_model),
        "n_layers": str(dec.n_layers),
        "n_heads": str(dec.n_heads),
        "d_ff": str(dec.d_ff),
        "vocab_size": str(dec.vocab_size),
        "max_seq_len": str(dec.max_seq_len),
        "max_enc_len": str(dec.max_enc_len),
        "max_sigs": str(dec.max_sigs),
        "source_model": source_model,
        "source_layer": source_layer,
    }
    save_safetensors(_flatten_params(dec.parameters()), path, metadata=meta, dtype="f32")
    quantize_file_hybrid_f16(path)


def _load_direct_weights_cpu(path: Path) -> DirectLatentWasmDecoderMLX:
    loaded = mx.load(str(path), return_metadata=True)
    tensors, meta = loaded if isinstance(loaded, tuple) else (loaded, {})
    dec = DirectLatentWasmDecoderMLX(
        d_in=int(meta["d_in"]),
        d_model=int(meta["d_model"]),
        n_layers=int(meta["n_layers"]),
        n_heads=int(meta["n_heads"]),
        d_ff=int(meta["d_ff"]),
        vocab_size=int(meta["vocab_size"]),
        max_seq_len=int(meta["max_seq_len"]),
        max_enc_len=int(meta["max_enc_len"]),
        max_sigs=int(meta["max_sigs"]),
        dropout=0.0,
    )
    items = [(k, v.astype(mx.float32)) for k, v in tensors.items()]
    dec.load_weights(items)
    mx.eval(dec.parameters())
    return dec


def _build_slice_and_memory_rows(forbidden_prompts: set[str]) -> list[dict[str, Any]]:
    """Curate leak-free byte/i64 slice and linear-memory token rows using new v4.0.0 vocab."""
    specs: list[tuple[str, list[str]]] = [
        (
            "Load unsigned byte at ptr a and return a[0] + b",
            ["local_get_0", "i32_load8_u_0", "local_get_1", "i32_add", "return"],
        ),
        (
            "Load unsigned byte from memory[a] and XOR with mask b",
            ["local_get_0", "i32_load8_u_0", "local_get_1", "i32_xor", "return"],
        ),
        (
            "Load unsigned byte at a and AND with b",
            ["local_get_0", "i32_load8_u_0", "local_get_1", "i32_and", "return"],
        ),
        (
            "Read byte a[0] and subtract b",
            ["local_get_0", "i32_load8_u_0", "local_get_1", "i32_sub", "return"],
        ),
        (
            "Store low byte of b into ptr a and return b & 255",
            [
                "local_get_0",
                "local_get_1",
                "i32_store8_0",
                "local_get_1",
                "i32_const_255" if "i32_const_255" in TYPED_NAME_TO_ID else "local_get_1",
                "return",
            ],
        ),
        (
            "Store low 8 bits of b at address a then return loaded byte",
            [
                "local_get_0",
                "local_get_1",
                "i32_store8_0",
                "local_get_0",
                "i32_load8_u_0",
                "return",
            ],
        ),
        (
            "XOR byte at ptr a in-place with key b and return updated byte",
            [
                "local_get_0",
                "local_get_0",
                "i32_load8_u_0",
                "local_get_1",
                "i32_xor",
                "i32_store8_0",
                "local_get_0",
                "i32_load8_u_0",
                "return",
            ],
        ),
        (
            "Add b to unsigned byte at a in memory and return stored byte",
            [
                "local_get_0",
                "local_get_0",
                "i32_load8_u_0",
                "local_get_1",
                "i32_add",
                "i32_store8_0",
                "local_get_0",
                "i32_load8_u_0",
                "return",
            ],
        ),
        (
            "Load byte at ptr a and load byte at ptr b then return a[0] + b[0]",
            ["local_get_0", "i32_load8_u_0", "local_get_1", "i32_load8_u_0", "i32_add", "return"],
        ),
        (
            "Load byte at ptr a and byte at ptr b and return a[0] ^ b[0]",
            ["local_get_0", "i32_load8_u_0", "local_get_1", "i32_load8_u_0", "i32_xor", "return"],
        ),
        (
            "Load 64-bit integer from ptr a, wrap to 32-bit, add b",
            ["local_get_0", "i64_load_0", "i32_wrap_i64", "local_get_1", "i32_add", "return"],
        ),
        (
            "Load i64 at ptr a, add i64 at ptr b, and wrap low 32 bits",
            [
                "local_get_0",
                "i64_load_0",
                "local_get_1",
                "i64_load_0",
                "i64_add",
                "i32_wrap_i64",
                "return",
            ],
        ),
        (
            "Store widened b as 64-bit int at address a and return low word",
            [
                "local_get_0",
                "local_get_1",
                "i64_extend_i32_s",
                "i64_store_0",
                "local_get_0",
                "i32_load_0",
                "return",
            ],
        ),
        (
            "Increment 64-bit word at address a by 1 and return wrapped low i32",
            [
                "local_get_0",
                "local_get_0",
                "i64_load_0",
                "i64_const_1",
                "i64_add",
                "i64_store_0",
                "local_get_0",
                "i64_load_0",
                "i32_wrap_i64",
                "return",
            ],
        ),
    ]
    rows: list[dict[str, Any]] = []
    for prompt, toks in specs:
        if prompt.strip().lower() in forbidden_prompts:
            continue
        if not all(t in TYPED_NAME_TO_ID for t in toks):
            continue
        rows.append(
            {
                "category": "memory_i32",
                "sig_id": CAT_TO_SIG["memory_i32"],
                "prompt": prompt,
                "tok_names": toks,
                "ids": [TYPED_NAME_TO_ID[t] for t in toks],
            }
        )
    return rows


def _pack_decoder_batch(
    batch: list[dict[str, Any]],
    seq_map: dict[str, np.ndarray],
    max_enc_len: int,
    max_seq_len: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    seqs = [seq_map[str(r["prompt"])][-max_enc_len:] for r in batch]
    h_pad, kv_mask = _pad_sequence_batch(seqs, bucket=True)
    if int(h_pad.shape[1]) > max_enc_len:
        h_pad = h_pad[:, -max_enc_len:, :]
        kv_mask = kv_mask[:, -max_enc_len:]
    bsz = len(batch)
    raw_len = max(min(len(r["ids"]), max_seq_len) for r in batch)
    step = 16 if max_seq_len > 64 else 8
    seq_len = min(max_seq_len, ((raw_len + step - 1) // step) * step)
    sigs = np.asarray([int(r["sig_id"]) for r in batch], dtype=np.int32)
    inp = np.full((bsz, seq_len), TYPED_BOS_ID, dtype=np.int32)
    tgt = np.zeros((bsz, seq_len), dtype=np.int32)
    tmask = np.zeros((bsz, seq_len), dtype=np.float32)
    for i, r in enumerate(batch):
        ids = [int(t) for t in r["ids"][:seq_len]]
        ln = len(ids)
        tgt[i, :ln] = ids
        tmask[i, :ln] = 1.0
        if ln > 1:
            inp[i, 1:ln] = ids[:-1]
    return (
        h_pad,
        kv_mask,
        mx.array(sigs, dtype=mx.int32),
        mx.array(inp, dtype=mx.int32),
        mx.array(tgt, dtype=mx.int32),
        mx.array(tmask, dtype=mx.float32),
    )


def _eval_validation_teacher_forced(
    dec: DirectLatentWasmDecoderMLX,
    rows: list[dict[str, Any]],
    seq_map: dict[str, np.ndarray],
    *,
    lora: QwenMidLoraBlocks | None = None,
    extractor: Qwen25CoderExtractor | None = None,
) -> dict[str, Any]:
    tok_hits_mx = mx.array(0, dtype=mx.int32)
    tok_tot_mx = mx.array(0, dtype=mx.int32)
    sig_hits_mx = mx.array(0, dtype=mx.int32)
    for s in range(0, len(rows), 64):
        sub = rows[s : s + 64]
        h_pad, kv_mask, sigs, inp, tgt, tmask = _pack_decoder_batch(
            sub, seq_map, dec.max_enc_len, dec.max_seq_len
        )
        if lora is not None and extractor is not None:
            h_eff = lora(h_pad, kv_mask, extractor)
        else:
            h_eff = h_pad
        logits, sig_logits = dec(h_eff, kv_mask, sigs, inp, training=False)
        valid = tmask > 0.5
        preds = mx.argmax(logits, axis=-1)
        sig_preds = mx.argmax(sig_logits, axis=-1)
        tok_hits_mx = tok_hits_mx + mx.sum(((preds == tgt) & valid).astype(mx.int32))
        tok_tot_mx = tok_tot_mx + mx.sum(valid.astype(mx.int32))
        sig_hits_mx = sig_hits_mx + mx.sum((sig_preds == sigs).astype(mx.int32))
    mx.eval(tok_hits_mx, tok_tot_mx, sig_hits_mx)
    tok_hits = int(tok_hits_mx.item())
    tok_tot = int(tok_tot_mx.item())
    sig_hits = int(sig_hits_mx.item())
    return {
        "n": len(rows),
        "val_token_acc": round(tok_hits / max(tok_tot, 1), 4),
        "val_sig_acc": round(sig_hits / max(len(rows), 1), 4),
    }


def _train_direct_stage(
    *,
    tag: str,
    dec: DirectLatentWasmDecoderMLX,
    lora: QwenMidLoraBlocks | None,
    extractor: Qwen25CoderExtractor | None,
    train_corpus: dict[str, list[dict[str, Any]]],
    train_comp: dict[str, list[dict[str, Any]]],
    val_rows: list[dict[str, Any]],
    seq_map: dict[str, np.ndarray],
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    class _StageModel(nn.Module):
        def __init__(self, d: DirectLatentWasmDecoderMLX, l_blk: QwenMidLoraBlocks | None) -> None:
            super().__init__()
            self.dec = d
            if l_blk is not None:
                self.lora = l_blk

    stage_mod = _StageModel(dec, lora)
    mx.eval(stage_mod.parameters())

    n_per_cat = 1200
    steps_per_epoch = max(1, (n_per_cat * len(CATEGORIES)) // max(batch_size, 1))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, min(steps_per_epoch, total_steps // 10))
    lr_sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.05, lr, warmup_steps),
            optim.cosine_decay(lr, max(1, total_steps - warmup_steps), end=lr * 0.05),
        ],
        [warmup_steps],
    )
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01)
    rng = random.Random(seed)

    def loss_fn(
        m: _StageModel,
        h_seq: mx.array,
        kv_mask: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tmask: mx.array,
    ) -> mx.array:
        if hasattr(m, "lora") and extractor is not None:
            h_eff = m.lora(h_seq, kv_mask, extractor)
        else:
            h_eff = h_seq
        tok_logits, sig_logits = m.dec(h_eff, kv_mask, sigs, inp, training=True)

        # Cross-entropy with label smoothing=0.02 masked over valid positions
        log_probs = tok_logits - mx.logsumexp(tok_logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(log_probs, tgt[:, :, None], axis=-1).squeeze(-1)
        smooth = -mx.mean(log_probs, axis=-1)
        tok_ce = 0.98 * nll + 0.02 * smooth
        tok_loss = mx.sum(tok_ce * tmask) / mx.maximum(mx.sum(tmask), 1.0)

        sig_ce = nn.losses.cross_entropy(sig_logits, sigs, reduction="mean")
        return tok_loss + 0.25 * sig_ce

    loss_and_grad = nn.value_and_grad(stage_mod, loss_fn)
    state = [stage_mod.state, opt.state]

    def step_fn(
        h_seq: mx.array,
        kv_mask: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tmask: mx.array,
    ) -> mx.array:
        loss, grads = loss_and_grad(stage_mod, h_seq, kv_mask, sigs, inp, tgt, tmask)
        opt.update(stage_mod, grads)
        return loss

    compiled_step = mx.compile(step_fn, inputs=state, outputs=state)

    best_val_acc = -1.0
    best_dec_weights = [(k, mx.array(v)) for k, v in _flatten_params(dec.parameters()).items()]
    best_lora_weights = (
        [(k, mx.array(v)) for k, v in _flatten_params(lora.parameters()).items()]
        if lora is not None
        else None
    )
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        pool: list[dict[str, Any]] = []
        for c in CATEGORIES:
            corpus_c = train_corpus.get(c, [])
            comp_c = train_comp.get(c, [])
            n_comp = min(len(comp_c), n_per_cat // 2) if comp_c else 0
            n_corp = min(len(corpus_c), n_per_cat - n_comp)
            if n_corp > 0:
                pool.extend(rng.choices(corpus_c, k=n_corp))
            if n_comp > 0:
                pool.extend(rng.choices(comp_c, k=n_comp))
        rng.shuffle(pool)

        losses: list[float] = []
        prev_loss: mx.array | None = None
        for s in range(0, len(pool) - batch_size + 1, batch_size):
            batch = pool[s : s + batch_size]
            h_pad, kv_mask, sigs, inp, tgt, tmask = _pack_decoder_batch(
                batch, seq_map, dec.max_enc_len, dec.max_seq_len
            )
            if prev_loss is not None:
                losses.append(float(prev_loss.item()))
            loss = compiled_step(h_pad, kv_mask, sigs, inp, tgt, tmask)
            mx.async_eval(state, loss)
            prev_loss = loss
        if prev_loss is not None:
            losses.append(float(prev_loss.item()))

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            vm = _eval_validation_teacher_forced(
                dec, val_rows, seq_map, lora=lora, extractor=extractor
            )
            print(
                f"  [{tag}] ep={ep:02d}/{epochs} loss={float(np.mean(losses)):.4f} "
                f"val_tok={vm['val_token_acc']:.4f} val_sig={vm['val_sig_acc']:.4f} "
                f"({time.perf_counter() - t0:.1f}s)"
            )
            if vm["val_token_acc"] > best_val_acc:
                best_val_acc = vm["val_token_acc"]
                best_dec_weights = [
                    (k, mx.array(v)) for k, v in _flatten_params(dec.parameters()).items()
                ]
                if lora is not None:
                    best_lora_weights = [
                        (k, mx.array(v)) for k, v in _flatten_params(lora.parameters()).items()
                    ]

    dec.load_weights(best_dec_weights)
    mx.eval(dec.parameters())
    if lora is not None and best_lora_weights is not None:
        lora.load_weights(best_lora_weights)
        mx.eval(lora.parameters())

    final_vm = _eval_validation_teacher_forced(
        dec, val_rows, seq_map, lora=lora, extractor=extractor
    )
    return {"val": final_vm, "train_seconds": round(time.perf_counter() - t0, 2)}


def _emit_direct_parity_fixture(
    ckpt_path: Path,
    extractor: Qwen25CoderExtractor,
    seq_map: dict[str, np.ndarray],
    out_path: Path,
    *,
    lora: QwenMidLoraBlocks | None,
    source_model: str,
    layer_end: int,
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
        if len(chosen) >= 4:
            break

    cpu_dec = _load_direct_weights_cpu(ckpt_path)
    samples: list[dict[str, Any]] = []
    for t in chosen:
        prompt = str(t["prompt"])
        arr = seq_map[prompt][-cpu_dec.max_enc_len :].astype(np.float32)
        h_mx = mx.array(arr[None, :, :], dtype=mx.float32)
        if lora is not None:
            h_mx = lora(h_mx, None, extractor)
            mx.eval(h_mx)
            arr = np.asarray(h_mx[0].tolist(), dtype=np.float32)
        rounded_seq = [[round(float(x), 6) for x in row] for row in arr]
        with mx.stream(mx.cpu):
            logits, pred_sig = cpu_dec.first_step_logits(
                mx.array([rounded_seq], dtype=mx.float32), sig_id=None
            )
            mx.eval(logits)
            logits_list = [round(float(v), 5) for v in logits.tolist()]
        samples.append(
            {
                "category": str(t["category"]),
                "prompt": prompt,
                "hidden_states": rounded_seq,
                "predicted_sig_id": int(pred_sig),
                "first_step_logits": logits_list,
            }
        )

    payload = {
        "schema_version": 1,
        "arch": DIRECT_ARCH,
        "source_model": source_model,
        "source_layer": f"layer_{layer_end}_lora" if lora is not None else f"layer_{layer_end}_seq",
        "d_in": int(cpu_dec.d_in),
        "vocab_size": int(cpu_dec.vocab_size),
        "samples": samples,
    }
    raw = json.dumps(payload, indent=2) + "\n"
    if re.search(r"/(Users|home)/", raw):
        raise ValueError("Refusing to write parity fixture containing host path")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DirectLatentWasmDecoder + Qwen2.5-Coder-1.5B LoRA (v4.0.0)"
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_15B_DIR)
    parser.add_argument("--model-name", type=str, default="Qwen2.5-Coder-1.5B-Instruct-4bit")
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "mlx" / "data" / "typed_corpus_v5"
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/vc-cache"))
    parser.add_argument("--epochs-stage1", type=int, default=20)
    parser.add_argument("--epochs-stage2", type=int, default=15)
    parser.add_argument("--batch-size-s1", type=int, default=64)
    parser.add_argument("--batch-size-s2", type=int, default=48)
    parser.add_argument("--lr-s1", type=float, default=8e-4)
    parser.add_argument("--lr-s2", type=float, default=3e-4)
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"Loading 4-bit extractor from {args.model_dir} ({args.model_name})...")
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

    print("Loading leak-free training & evaluation pools...")
    plb_suite = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    order_tasks = build_order_sensitivity_suite()
    slice_prompts: set[str] = set()
    slice_suite_path = ROOT / "benchmarks" / "slice_bench_v1" / "suite.json"
    if slice_suite_path.is_file():
        slice_suite = json.loads(slice_suite_path.read_text(encoding="utf-8"))
        slice_prompts = {
            str(t.get("prompt", "")).strip().lower() for t in slice_suite.get("tasks", [])
        }

    forbidden_prompts = (
        {str(t["prompt"]).strip().lower() for t in order_tasks}
        | {
            str(t["prompt"]).strip().lower()
            for k in ("zero_shot_tasks", "disambiguation_tasks")
            for t in plb_suite.get(k, [])
        }
        | slice_prompts
    )
    _, _, _, _ = _load_exclusion_sets()

    corpus_by_cat, comp_by_cat, filtered_leaks = _load_training_pools(
        args.corpus_dir, max_corpus_per_cat=2500
    )
    val_rng = random.Random(4001)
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
    slice_rows = _build_slice_and_memory_rows(existing_prompts | forbidden_prompts)
    pair_rows = [r for pair in contrast_pairs for r in pair]
    pair_by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for pr in pair_rows:
        pair_by_cat.setdefault(str(pr["category"]), []).append(pr)

    train_comp: dict[str, list[dict[str, Any]]] = {}
    for c in CATEGORIES:
        extra_slice = slice_rows * 6 if c == "memory_i32" else []
        train_comp[c] = (
            list(comp_by_cat.get(c, []))
            + list(order_contrast_rows.get(c, [])) * 4
            + list(mp_by_cat.get(c, [])) * 2
            + pair_by_cat.get(c, [])
            + extra_slice
        )

    all_prompts = sorted(
        {str(x["prompt"]) for lst in train_corpus.values() for x in lst}
        | {str(x["prompt"]) for lst in train_comp.values() for x in lst}
        | {str(x["prompt"]) for x in val_rows}
        | {str(t["prompt"]) for t in plb_suite["zero_shot_tasks"]}
        | {str(t["prompt"]) for t in plb_suite["disambiguation_tasks"]}
        | {str(t["prompt"]) for t in order_tasks}
    )
    prompt_sig = hashlib.sha256(
        (f"{args.model_dir.name}:{len(all_prompts)}\n" + "\n".join(all_prompts)).encode("utf-8")
    ).hexdigest()[:16]
    seq_cache_st = (
        args.cache_dir / f"direct_seq_{prompt_sig}_l{layer_start}_{layer_end}_d{d_in}.safetensors"
    )
    seq_cache_path = (
        args.cache_dir / f"direct_seq_{prompt_sig}_l{layer_start}_{layer_end}_d{d_in}.npz"
    )
    t_ext0 = time.perf_counter()
    if seq_cache_st.is_file():
        print(f"Loading packed cached sequences from {seq_cache_st}...")
        loaded_seq = load_packed_sequence_cache(seq_cache_st, ("hs", "he"))
        h_start_list, h_end_list = loaded_seq["hs"], loaded_seq["he"]
    elif seq_cache_path.is_file():
        print(f"Loading cached sequences from {seq_cache_path}...")
        with np.load(seq_cache_path) as data:
            h_start_list = [data[f"hs_{i}"] for i in range(len(all_prompts))]
            h_end_list = [data[f"he_{i}"] for i in range(len(all_prompts))]
    else:
        print(
            f"Extracting H_{layer_start} + H_{layer_end} sequences for {len(all_prompts)} prompts..."
        )
        h_start_list, h_end_list = extract_mid_sequences(
            ext,
            all_prompts,
            batch_size=32,
            max_seq_len=DIRECT_MAX_ENC_LEN,
            layer_start=layer_start,
            layer_end=layer_end,
        )
        save_packed_sequence_cache(seq_cache_st, {"hs": h_start_list, "he": h_end_list})

    h_start_map = dict(zip(all_prompts, h_start_list, strict=True))
    h_end_map = dict(zip(all_prompts, h_end_list, strict=True))
    print(
        f"Ready {len(all_prompts)} sequences in {time.perf_counter() - t_ext0:.2f}s (filtered={filtered_leaks})"
    )

    mx.random.seed(4000)
    dec = DirectLatentWasmDecoderMLX(d_in=d_in)
    mx.eval(dec.parameters())
    _verify_batched_parity(dec, d_in)

    print("\n=== Stage 1: DirectLatentWasmDecoder on Frozen H_14 ===")
    s1_info = _train_direct_stage(
        tag="stage1_frozen_h14",
        dec=dec,
        lora=None,
        extractor=None,
        train_corpus=train_corpus,
        train_comp=train_comp,
        val_rows=val_rows,
        seq_map=h_end_map,
        epochs=args.epochs_stage1,
        batch_size=args.batch_size_s1,
        lr=args.lr_s1,
        seed=4001,
    )
    cand_s1_path = args.cache_dir / "direct_cand_stage1.safetensors"
    _save_direct_checkpoint(
        dec,
        cand_s1_path,
        source_model=args.model_name,
        source_layer=f"layer_{layer_end}_seq",
    )
    print("Evaluating Stage 1 E2E through Rust manifold binary...")
    s1_e2e = _eval_manifold_resampler_e2e(
        args.binary,
        cand_s1_path,
        h_end_map,
        lora=None,
        extractor=None,
        plb_suite=plb_suite,
        order_tasks=order_tasks,
    )
    print(
        f"Stage 1 E2E: ZS={s1_e2e['zero_shot_solved']}/{s1_e2e['zero_shot_total']} "
        f"Ord={s1_e2e['order_sensitivity_solved']}/{s1_e2e['order_sensitivity_total']} "
        f"Dis={s1_e2e['disambiguation_solved']}/{s1_e2e['disambiguation_total']}"
    )

    mx.clear_cache()

    print("\n=== Stage 2: Joint LoRA (layers 10..14) + DirectLatentWasmDecoder ===")
    lora = QwenMidLoraBlocks(ext, layer_start=layer_start, layer_end=layer_end)
    mx.eval(lora.parameters())
    s2_info = _train_direct_stage(
        tag="stage2_lora_h10_14",
        dec=dec,
        lora=lora,
        extractor=ext,
        train_corpus=train_corpus,
        train_comp=train_comp,
        val_rows=val_rows,
        seq_map=h_start_map,
        epochs=args.epochs_stage2,
        batch_size=args.batch_size_s2,
        lr=args.lr_s2,
        seed=4002,
    )
    cand_s2_path = args.cache_dir / "direct_cand_stage2.safetensors"
    _save_direct_checkpoint(
        dec,
        cand_s2_path,
        source_model=args.model_name,
        source_layer=f"layer_{layer_end}_lora",
    )
    print("Evaluating Stage 2 E2E through Rust manifold binary...")
    s2_e2e = _eval_manifold_resampler_e2e(
        args.binary,
        cand_s2_path,
        h_start_map,
        lora=lora,
        extractor=ext,
        plb_suite=plb_suite,
        order_tasks=order_tasks,
    )
    print(
        f"Stage 2 E2E: ZS={s2_e2e['zero_shot_solved']}/{s2_e2e['zero_shot_total']} "
        f"Ord={s2_e2e['order_sensitivity_solved']}/{s2_e2e['order_sensitivity_total']} "
        f"Dis={s2_e2e['disambiguation_solved']}/{s2_e2e['disambiguation_total']}"
    )

    s1_key = (
        int(s1_e2e["zero_shot_solved"]),
        int(s1_e2e["order_sensitivity_solved"]),
        int(s1_e2e["disambiguation_solved"]),
    )
    s2_key = (
        int(s2_e2e["zero_shot_solved"]),
        int(s2_e2e["order_sensitivity_solved"]),
        int(s2_e2e["disambiguation_solved"]),
    )
    if s2_key >= s1_key:
        winner = "stage2_lora_direct_decoder"
        best_e2e = s2_e2e
        best_cand = cand_s2_path
        win_lora: QwenMidLoraBlocks | None = lora
        win_seq_map = h_start_map
    else:
        winner = "stage1_frozen_direct_decoder"
        best_e2e = s1_e2e
        best_cand = cand_s1_path
        win_lora = None
        win_seq_map = h_end_map

    cand_zs = int(best_e2e["zero_shot_solved"])
    cand_ord = int(best_e2e["order_sensitivity_solved"])
    promoted = (cand_zs > BASELINE_15B_ZS) and (cand_ord > BASELINE_15B_ORD)

    models_dir = ROOT / "models"
    direct_out = models_dir / "direct_latent_decoder_v1.safetensors"
    lora_out = models_dir / "qwen25_15b_direct_lora_v1.safetensors"
    parity_out = ROOT / "benchmarks" / "fixtures" / "direct_latent_decoder_parity_v1.json"

    if promoted:
        direct_out.write_bytes(best_cand.read_bytes())
        if win_lora is not None:
            _save_lora_checkpoint(win_lora, lora_out, source_model=args.model_name)
        _emit_direct_parity_fixture(
            direct_out,
            ext,
            win_seq_map,
            parity_out,
            lora=win_lora,
            source_model=args.model_name,
            layer_end=layer_end,
        )
        print(f"\nPROMOTED {winner} -> {direct_out} (ZS={cand_zs}/40, Ord={cand_ord}/20)")
    else:
        _emit_direct_parity_fixture(
            best_cand,
            ext,
            win_seq_map,
            parity_out,
            lora=win_lora,
            source_model=args.model_name,
            layer_end=layer_end,
        )
        print(
            f"\nPromotion gate NOT met (ZS={cand_zs} <= {BASELINE_15B_ZS} or "
            f"Ord={cand_ord} <= {BASELINE_15B_ORD}); keeping existing models intact."
        )

    results_payload = {
        "schema_version": 1,
        "arch": DIRECT_ARCH,
        "source_model": args.model_name,
        "d_in": d_in,
        "d_model": DIRECT_D_MODEL,
        "n_layers": DIRECT_N_LAYERS,
        "n_heads": DIRECT_N_HEADS,
        "d_ff": DIRECT_D_FF,
        "vocab_size": TYPED_VOCAB_SIZE,
        "layer_range": [layer_start, layer_end],
        "lora_config": {
            "rank": LORA_RANK,
            "alpha": int(LORA_ALPHA),
            "targets": list(LORA_TARGET_PROJS),
        },
        "baseline_15b_bottleneck_v300": {
            "zero_shot_solved": BASELINE_15B_ZS,
            "order_sensitivity_solved": BASELINE_15B_ORD,
        },
        "winner": winner,
        "promoted": promoted,
        "promoted_decoder": "models/direct_latent_decoder_v1.safetensors" if promoted else None,
        "promoted_lora": (
            "models/qwen25_15b_direct_lora_v1.safetensors"
            if promoted and win_lora is not None
            else None
        ),
        "dataset": {
            "unique_prompts": len(all_prompts),
            "filtered_leaks": filtered_leaks,
            "val_rows": len(val_rows),
            "slice_rows": len(slice_rows),
        },
        "stage1_frozen_h14": {**s1_info, "end_to_end": s1_e2e},
        "stage2_lora_h10_14": {**s2_info, "end_to_end": s2_e2e},
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    res_path = ROOT / "benchmarks" / "results" / "direct_latent_decoder_v1_results.json"
    write_clean_json(res_path, results_payload)
    print(f"Saved results -> {res_path} in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
