#!/usr/bin/env python3
"""Train & benchmark CAFT (arXiv:2602.02977) part-whole neural compiler checkpoints on Apple Silicon MLX:

1. `models/spec_encoder_caft_v1.safetensors` — Hierarchical part-whole I/O encoder with residual
   part adapter (`sub_fc`/`sub_ln`, `adapter_fc1`/`adapter_fc2`/`adapter_ln`) trained with two-scale
   SigLIP sigmoid alignment (`L_part` over `AttnPool(s_sub, p_fine)` + `L_whole` + `z_v3` anchor).
2. `models/value_expert_caft_v1.safetensors` — Distributional critic augmented with CAFT `AttnPool`
   over `M=8` latent program-part slots (`part_dim=64`), worst-case & mean grounding stats, and
   auxiliary part-level SigLIP anti-spec-gaming loss.

Evaluates strictly side-by-side against `v0.8.0` defaults (`spec_encoder_v3`, `value_expert_v2`,
`latent_flow_v1`, `decoder_v3`) on held-out validation + 500-program `dataset_v2` test split and writes
`benchmarks/results/caft_v1_results.json` and `benchmarks/fixtures/caft_v1_parity.json`.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from model import (
    PAIR_FEAT_DIM,
    SpecEncoderV2,
    TransformerBlock,
    _flatten_params,
    encode_spec_pairs,
    gelu_tanh,
    load_decoder_safetensors,
    load_encoder_safetensors,
)
from oracle_client import OracleClient, repo_root
from train_v3_rlvr import (
    MAX_SEQ_LEN_V3,
    BatchZ3Verifier,
    passes_stack_mask_v24,
    prepare_datasets,
)
from train_v4_pi1 import (
    VALUE_BINS,
    VALUE_WEIGHTS,
    Z_DIM,
    LatentFlowV1,
    ValueExpertV1,
    _auc_binary,
    _eval_decoder_with_adv,
    _spearman_corr,
    _time_sin_cos_np,
)
from train_v5_recap import (
    _load_flow_safetensors,
    _load_value_safetensors,
    _make_verbose_z3_bloat,
)
from vocab import MAX_TOKEN_PARAMS, NAME_TO_ID, PAD_ID, VOCAB_SIZE

CONST3_ID = NAME_TO_ID["i32_const_3"]
AND_ID = NAME_TO_ID["i32_and"]
OR_ID = NAME_TO_ID["i32_or"]
RET_ID = NAME_TO_ID["return"]

PROG_FINE_SLOTS = 8
VALUE_CAFT_SLOTS = 8
VALUE_CAFT_PART_DIM = 64


class SpecEncoderCaftV1(nn.Module):
    """Part-whole Set-Transformer encoder matching `crates/vc-bridge/src/encoder.rs` `CaftV1`."""

    def __init__(
        self, z_dim: int = Z_DIM, hidden: int = 256, max_params: int = MAX_TOKEN_PARAMS
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.pair_fc1 = nn.Linear(PAIR_FEAT_DIM, hidden)
        self.pair_ln = nn.LayerNorm(hidden, eps=1e-5)
        self.sub_fc = nn.Linear(hidden, hidden)
        self.sub_ln = nn.LayerNorm(hidden, eps=1e-5)
        self.adapter_fc1 = nn.Linear(hidden, hidden)
        self.adapter_fc2 = nn.Linear(hidden, hidden)
        self.adapter_ln = nn.LayerNorm(hidden, eps=1e-5)
        self.attn1 = TransformerBlock(hidden, 4, hidden * 2)
        self.attn2 = TransformerBlock(hidden, 4, hidden * 2)
        self.attn_pool = nn.Linear(hidden, 1)
        self.param_emb = nn.Embedding(max_params + 1, hidden)
        self.out_fc1 = nn.Linear(hidden * 4, hidden)
        self.out_ln1 = nn.LayerNorm(hidden, eps=1e-5)
        self.out_fc2 = nn.Linear(hidden, z_dim)
        self.out_ln2 = nn.LayerNorm(z_dim, eps=1e-5)

    def forward_with_parts(
        self,
        pair_feats: mx.array,  # [B, K, PAIR_FEAT_DIM]
        pair_mask: mx.array,  # [B, K]
        num_params: mx.array,  # [B]
    ) -> tuple[mx.array, mx.array]:
        h0 = self.pair_ln(gelu_tanh(self.pair_fc1(pair_feats)))
        s_sub = self.sub_ln(gelu_tanh(self.sub_fc(h0)))
        ad = self.adapter_fc2(gelu_tanh(self.adapter_fc1(s_sub)))
        h = self.adapter_ln(s_sub + ad)

        key_mask = (1.0 - pair_mask)[:, None, None, :] * -1e9
        h = self.attn1(h, key_mask)
        h = self.attn2(h, key_mask)

        m = pair_mask[..., None]
        denom = mx.maximum(m.sum(axis=1), 1.0)
        mean_pool = (h * m).sum(axis=1) / denom

        very_neg = mx.full(h.shape, -1e9, dtype=h.dtype)
        max_pool = mx.where(m > 0.5, h, very_neg).max(axis=1)

        gate_logits = self.attn_pool(h) + (1.0 - m) * -1e9
        attn_w = mx.softmax(gate_logits, axis=1)
        attn_pool = (h * attn_w).sum(axis=1)

        p_emb = self.param_emb(num_params)
        cat = mx.concatenate([attn_pool, mean_pool, max_pool, p_emb], axis=-1)
        z = self.out_ln1(gelu_tanh(self.out_fc1(cat)))
        z = self.out_ln2(self.out_fc2(z))
        return z, s_sub

    def __call__(
        self,
        pair_feats: mx.array,
        pair_mask: mx.array,
        num_params: mx.array,
    ) -> mx.array:
        return self.forward_with_parts(pair_feats, pair_mask, num_params)[0]


class ProgramTreeEncoder(nn.Module):
    """Training-only fine-to-coarse AST token encoder producing `(p_coarse, p_fine)`."""

    def __init__(self, z_dim: int = Z_DIM, n_slots: int = PROG_FINE_SLOTS) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.n_slots = n_slots
        self.tok_emb = nn.Embedding(VOCAB_SIZE, z_dim)
        self.pos_emb = nn.Embedding(MAX_SEQ_LEN_V3, z_dim)
        self.param_emb = nn.Embedding(MAX_TOKEN_PARAMS + 1, z_dim)
        self.blk1 = TransformerBlock(z_dim, 4, z_dim * 2)
        self.blk2 = TransformerBlock(z_dim, 4, z_dim * 2)
        self.fine_ln = nn.LayerNorm(z_dim, eps=1e-5)
        self.coarse_ln = nn.LayerNorm(z_dim, eps=1e-5)

    def __call__(self, tokens: mx.array, num_params: mx.array) -> tuple[mx.array, mx.array]:
        b, t = tokens.shape
        pos = mx.arange(t)[None, :]
        x = self.tok_emb(tokens) + self.pos_emb(pos) + self.param_emb(num_params)[:, None, :]
        active = (tokens != PAD_ID).astype(mx.float32)
        key_mask = (1.0 - active)[:, None, None, :] * -1e9
        h = self.blk1(x, key_mask)
        h = self.blk2(h, key_mask)

        # Reshape [B, 24, D] -> [B, 8, 3, D] masked mean pool over AST spans.
        span_len = t // self.n_slots
        h_spans = h.reshape(b, self.n_slots, span_len, self.z_dim)
        m_spans = active.reshape(b, self.n_slots, span_len, 1)
        denom_s = mx.maximum(m_spans.sum(axis=2), 1.0)
        p_fine = self.fine_ln((h_spans * m_spans).sum(axis=2) / denom_s)

        m_all = active[..., None]
        p_coarse = self.coarse_ln((h * m_all).sum(axis=1) / mx.maximum(m_all.sum(axis=1), 1.0))
        return p_coarse, p_fine


class _CaftAlignTrainer(nn.Module):
    def __init__(self, enc: SpecEncoderCaftV1, prog_enc: ProgramTreeEncoder) -> None:
        super().__init__()
        self.enc = enc
        self.prog = prog_enc
        self.logit_tau_p = mx.array([math_log(10.0)], dtype=mx.float32)
        self.bias_p = mx.array([-4.0], dtype=mx.float32)
        self.logit_tau_w = mx.array([math_log(10.0)], dtype=mx.float32)
        self.bias_w = mx.array([-4.0], dtype=mx.float32)


def math_log(x: float) -> float:
    return float(np.log(x))


def _l2_norm(x: mx.array, axis: int = -1) -> mx.array:
    return x / mx.sqrt(mx.maximum(mx.sum(x * x, axis=axis, keepdims=True), 1e-12))


class ValueExpertCaftV1(nn.Module):
    """CAFT `AttnPool` distributional value critic matching `crates/vc-bridge/src/value.rs`."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        hidden_dim: int = 384,
        num_bins: int = VALUE_BINS,
        num_prog_slots: int = VALUE_CAFT_SLOTS,
        part_dim: int = VALUE_CAFT_PART_DIM,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim
        self.num_bins = num_bins
        self.num_prog_slots = num_prog_slots
        self.part_dim = part_dim

        self.prog_parts_proj = nn.Linear(z_dim, num_prog_slots * part_dim)
        self.prog_parts_ln = nn.LayerNorm(part_dim, eps=1e-5)
        self.spec_q_proj = nn.Linear(z_dim, part_dim)
        self.spec_q_ln = nn.LayerNorm(part_dim, eps=1e-5)

        in_dim = z_dim * 3 + part_dim * 2 + 4
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.head = nn.Linear(hidden_dim, num_bins)

    def forward_with_grounding(
        self,
        z: mx.array,  # [B, Z]
        z_cond: mx.array,  # [B, Z]
        spec_parts: mx.array,  # [B, K, Z]
        pair_mask: mx.array,  # [B, K]
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        b, _k, _ = spec_parts.shape
        raw_slots = gelu_tanh(self.prog_parts_proj(z)).reshape(
            b, self.num_prog_slots, self.part_dim
        )
        p_fine = self.prog_parts_ln(raw_slots)  # [B, M, Dp]

        q_k = self.spec_q_ln(gelu_tanh(self.spec_q_proj(spec_parts)))  # [B, K, Dp]
        scale = 1.0 / float(np.sqrt(self.part_dim))
        attn_logits = (q_k @ p_fine.transpose(0, 2, 1)) * scale  # [B, K, M]
        alpha = mx.softmax(attn_logits, axis=-1)  # [B, K, M]
        p_tg = alpha @ p_fine  # [B, K, Dp]

        dot = mx.sum(p_tg * q_k, axis=-1)
        nq = mx.sqrt(mx.maximum(mx.sum(q_k * q_k, axis=-1), 1e-12))
        ntg = mx.sqrt(mx.maximum(mx.sum(p_tg * p_tg, axis=-1), 1e-12))
        sims = dot / mx.maximum(nq * ntg, 1e-8)  # [B, K]

        m_f = pair_mask.astype(mx.float32)
        count = mx.maximum(mx.sum(m_f, axis=1), 1.0)
        mean_sim = mx.sum(sims * m_f, axis=1) / count

        sims_for_min = mx.where(m_f > 0.5, sims, mx.full(sims.shape, 1e9, dtype=sims.dtype))
        min_idx = mx.argmin(sims_for_min, axis=1)  # [B]
        min_sim = mx.where(m_f > 0.5, sims, mx.full(sims.shape, 1e9, dtype=sims.dtype)).min(axis=1)
        max_sim = mx.where(m_f > 0.5, sims, mx.full(sims.shape, -1e9, dtype=sims.dtype)).max(axis=1)
        var_sim = mx.sum(((sims - mean_sim[:, None]) ** 2) * m_f, axis=1) / count
        std_sim = mx.sqrt(mx.maximum(var_sim, 1e-8))

        tg_mean = mx.sum(p_tg * m_f[..., None], axis=1) / count[:, None]
        one_hot_min = (mx.arange(sims.shape[1])[None, :] == min_idx[:, None]).astype(mx.float32)
        tg_worst = mx.sum(p_tg * one_hot_min[..., None], axis=1)

        feats = mx.concatenate(
            [
                z,
                z_cond,
                mx.abs(z - z_cond),
                tg_mean,
                tg_worst,
                min_sim[:, None],
                mean_sim[:, None],
                std_sim[:, None],
                max_sim[:, None],
            ],
            axis=-1,
        )
        h1 = gelu_tanh(self.ln1(self.fc1(feats)))
        h2 = gelu_tanh(self.ln2(self.fc2(h1)))
        logits = self.head(h2)
        return logits, sims, min_sim, mean_sim, alpha


def _save_caft_encoder(enc: SpecEncoderCaftV1, path: Path) -> None:
    flat = _flatten_params(enc.parameters())
    mx.eval(*flat.values())
    meta = {"arch": "spec_encoder_caft_v1", "z_dim": str(enc.z_dim)}
    mx.save_safetensors(str(path), flat, metadata=meta)


def _save_caft_value(model: ValueExpertCaftV1, path: Path) -> None:
    flat = _flatten_params(model.parameters())
    mx.eval(*flat.values())
    meta = {
        "arch": "value_expert_caft_v1",
        "z_dim": str(model.z_dim),
        "hidden_dim": str(model.hidden_dim),
        "num_bins": str(model.num_bins),
        "num_prog_slots": str(model.num_prog_slots),
        "part_dim": str(model.part_dim),
    }
    mx.save_safetensors(str(path), flat, metadata=meta)


def _encoder_v2_with_parts(
    enc: SpecEncoderV2, rows: list[dict[str, Any]], bs: int = 128
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(z_whole, post_attn2_parts)` matching Rust `EncoderImpl::V2`."""
    zs: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    for s in range(0, len(rows), bs):
        ch = rows[s : s + bs]
        feats = mx.array(np.stack([r["full_feats"] for r in ch], axis=0))
        masks = mx.array(np.stack([r["full_mask"] for r in ch], axis=0))
        nps = mx.array(np.asarray([r["num_params"] for r in ch], dtype=np.int32))
        h = enc.pair_ln(gelu_tanh(enc.pair_fc1(feats)))
        key_mask = (1.0 - masks)[:, None, None, :] * -1e9
        h = enc.attn1(h, key_mask)
        h = enc.attn2(h, key_mask)
        m = masks[..., None]
        mean_pool = (h * m).sum(axis=1) / mx.maximum(m.sum(axis=1), 1.0)
        very_neg = mx.full(h.shape, -1e9, dtype=h.dtype)
        max_pool = mx.where(m > 0.5, h, very_neg).max(axis=1)
        attn_w = mx.softmax(enc.attn_pool(h) + (1.0 - m) * -1e9, axis=1)
        attn_pool = (h * attn_w).sum(axis=1)
        cat = mx.concatenate([attn_pool, mean_pool, max_pool, enc.param_emb(nps)], axis=-1)
        z = enc.out_ln2(enc.out_fc2(enc.out_ln1(gelu_tanh(enc.out_fc1(cat)))))
        mx.eval(z, h)
        zs.append(np.asarray(z.tolist(), dtype=np.float32))
        ps.append(np.asarray(h.tolist(), dtype=np.float32))
    return np.concatenate(zs, axis=0), np.concatenate(ps, axis=0)


def _train_spec_encoder_caft(
    train_rows: list[dict[str, Any]],
    enc_v3_path: Path,
    out_path: Path,
    seed: int = 77,
) -> SpecEncoderCaftV1:
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    v3_weights, _ = mx.load(str(enc_v3_path), return_metadata=True)
    enc = SpecEncoderCaftV1()
    cur_flat = _flatten_params(enc.parameters())
    warm = [(k, v) for k, v in v3_weights.items() if k in cur_flat]
    enc.load_weights(warm, strict=False)
    mx.eval(enc.parameters())

    enc_v3 = load_encoder_safetensors(str(enc_v3_path))
    assert isinstance(enc_v3, SpecEncoderV2)

    all_feats = np.stack([r["full_feats"] for r in train_rows], axis=0)
    all_masks = np.stack([r["full_mask"] for r in train_rows], axis=0)
    all_nps = np.asarray([int(r["num_params"]) for r in train_rows], dtype=np.int32)
    z_v3_chunks: list[np.ndarray] = []
    for s in range(0, len(train_rows), 256):
        z_v3_chunks.append(
            np.asarray(
                enc_v3(
                    mx.array(all_feats[s : s + 256]),
                    mx.array(all_masks[s : s + 256]),
                    mx.array(all_nps[s : s + 256]),
                ).tolist(),
                dtype=np.float32,
            )
        )
    all_z_v3 = np.concatenate(z_v3_chunks, axis=0)

    toks_arr = np.full((len(train_rows), MAX_SEQ_LEN_V3), PAD_ID, dtype=np.int32)
    for i, r in enumerate(train_rows):
        seq = r["tokens"][:MAX_SEQ_LEN_V3]
        toks_arr[i, : len(seq)] = seq

    prog_enc = ProgramTreeEncoder()
    trainer = _CaftAlignTrainer(enc, prog_enc)
    opt = optim.AdamW(learning_rate=1.8e-4, weight_decay=1e-4)

    def loss_fn(
        m: _CaftAlignTrainer,
        fb: mx.array,
        mb: mx.array,
        npb: mx.array,
        tb: mx.array,
        zv3_b: mx.array,
    ) -> mx.array:
        b = fb.shape[0]
        z_whole, s_sub = m.enc.forward_with_parts(fb, mb, npb)
        p_coarse, p_fine = m.prog(tb, npb)

        z_n = _l2_norm(z_whole, axis=-1)
        p_cn = _l2_norm(p_coarse, axis=-1)
        sim_w = z_n @ p_cn.T  # [B, B]
        eye = mx.eye(b, dtype=mx.float32)
        y = 2.0 * eye - 1.0
        tau_w = mx.exp(mx.clip(m.logit_tau_w, -1.0, 4.0))
        loss_whole = mx.mean(-nn.log_sigmoid(y * (tau_w * sim_w + m.bias_w)))

        # Pairwise AttnPool(s_sub[j], p_fine[i]): q=[B,K,D], v=[B,M,D] -> [B_j, B_i, K, D]
        q = _l2_norm(s_sub, axis=-1)
        v = _l2_norm(p_fine, axis=-1)
        # [B_j, 1, K, D] @ [1, B_i, D, M] -> [B_j, B_i, K, M]
        attn_logits = (q[:, None, :, :] @ v[None, :, :, :].transpose(0, 1, 3, 2)) * (
            1.0 / float(np.sqrt(Z_DIM))
        )
        attn_w = mx.softmax(attn_logits, axis=-1)  # [B_j, B_i, K, M]
        p_tg = attn_w @ v[None, :, :, :]  # [B_j, B_i, K, D]
        p_tg_n = _l2_norm(p_tg, axis=-1)
        part_sim = mx.sum(p_tg_n * q[:, None, :, :], axis=-1)  # [B_j, B_i, K]

        tau_p = mx.exp(mx.clip(m.logit_tau_p, -1.0, 4.0))
        part_sig = -nn.log_sigmoid(y[:, :, None] * (tau_p * part_sim + m.bias_p))
        k_mask = mb[:, None, :]
        loss_part = mx.sum(part_sig * k_mask) / mx.maximum(mx.sum(k_mask) * float(b), 1.0)

        loss_anchor = mx.mean((z_whole - zv3_b) ** 2)
        return loss_whole + loss_part + 0.65 * loss_anchor

    loss_and_grad = nn.value_and_grad(trainer, loss_fn)
    bs = 48
    n_train = len(train_rows)
    for _epoch in range(10):
        perm = rng.permutation(n_train)
        for s in range(0, min(n_train, 6_000), bs):
            b = perm[s : s + bs]
            if len(b) < 8:
                continue
            _, grads = loss_and_grad(
                trainer,
                mx.array(all_feats[b]),
                mx.array(all_masks[b]),
                mx.array(all_nps[b]),
                mx.array(toks_arr[b]),
                mx.array(all_z_v3[b]),
            )
            opt.update(trainer, grads)
            mx.eval(trainer.parameters(), opt.state)

    _save_caft_encoder(trainer.enc, out_path)
    return trainer.enc


def _make_spec_gaming_variant(toks: list[int], num_params: int) -> list[int] | None:
    """Create a realistic bin-2 candidate by masking low bits (`p0 | ...` / `... & 3`)."""
    if num_params == 0 or not toks or toks[-1] != RET_ID or len(toks) + 2 > MAX_SEQ_LEN_V3:
        return None
    if len(toks) % 2 == 0:
        return [*toks[:-1], CONST3_ID, AND_ID, RET_ID]
    return [*toks[:-1], CONST3_ID, OR_ID, RET_ID]


def _collect_caft_trajectories(
    train_rows: list[dict[str, Any]],
    probes: dict[str, list[list[int]]],
    enc_v3: SpecEncoderV2,
    decoder_v3: Any,
    flow_v1: LatentFlowV1,
    oracle: OracleClient,
    z3: BatchZ3Verifier,
    *,
    num_specs: int = 2_400,
    seed: int = 3026,
) -> tuple[dict[str, Any], np.ndarray]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    chosen = rng.sample(train_rows, min(num_specs, len(train_rows)))
    z_cond_all, parts_v3_all = _encoder_v2_with_parts(enc_v3, chosen)

    n_chosen = len(chosen)
    flow_k = 4
    n_steps = flow_v1.n_steps
    dt = 1.0 / float(n_steps)
    z_flow_batch = np_rng.normal(0.0, 0.35, size=(n_chosen * flow_k, Z_DIM)).astype(np.float32)
    z_flow_batch[0::flow_k] = 0.0
    zc_rep = np.repeat(z_cond_all, flow_k, axis=0)
    z_mx = mx.array(z_flow_batch)
    zc_mx = mx.array(zc_rep)
    for step in range(n_steps):
        t_arr = np.full((n_chosen * flow_k,), step * dt, dtype=np.float32)
        t_emb = mx.array(_time_sin_cos_np(t_arr, flow_v1.t_dim))
        z_mx = z_mx + dt * flow_v1(z_mx, zc_mx, t_emb)
    mx.eval(z_mx)
    flow_props = np.asarray(z_mx.tolist(), dtype=np.float32).reshape(n_chosen, flow_k, Z_DIM)

    samples_z: list[np.ndarray] = []
    samples_zc: list[np.ndarray] = []
    samples_parts: list[np.ndarray] = []
    samples_mask: list[np.ndarray] = []
    samples_row: list[dict[str, Any]] = []
    decode_items: list[tuple[np.ndarray, int]] = []

    for i, r in enumerate(chosen):
        zc = z_cond_all[i]
        sp = parts_v3_all[i]
        pm = r["full_mask"].astype(np.float32)
        cand_zs = [
            zc,
            zc + np_rng.normal(0.0, 0.25, size=(Z_DIM,)).astype(np.float32),
            zc + np_rng.normal(0.0, 0.60, size=(Z_DIM,)).astype(np.float32),
            flow_props[i, 0],
            flow_props[i, 1],
            z_cond_all[(i + 97) % n_chosen],
        ]
        for cz in cand_zs:
            samples_z.append(cz)
            samples_zc.append(zc)
            samples_parts.append(sp)
            samples_mask.append(pm)
            samples_row.append(r)
            decode_items.append((cz, int(r["num_params"])))

    decoded_toks: list[list[int]] = [[] for _ in decode_items]
    for np_val in (0, 1, 2):
        idxs = [k for k, (_cz, n) in enumerate(decode_items) if n == np_val]
        for s in range(0, len(idxs), 128):
            b_idxs = idxs[s : s + 128]
            z_b = mx.array(np.stack([decode_items[k][0] for k in b_idxs], axis=0))
            outs = decoder_v3.decode_batch_masked(z_b, np_val, temperature=0.0)
            for k, seq in zip(b_idxs, outs):
                decoded_toks[k] = seq

    eval_payload = [
        {
            "num_params": int(r["num_params"]),
            "tokens": decoded_toks[k],
            "cases": [
                {"args": a, "expect_i32": int(y)}
                for a, y in zip(probes[str(r["num_params"])], r["outputs"])
            ],
        }
        for k, r in enumerate(samples_row)
    ]
    eval_res = oracle.eval_tokens_batch(eval_payload)
    z3_queries: list[tuple[int, int, list[int], list[int]]] = []
    rates = np.zeros((len(eval_res),), dtype=np.float32)
    for k, (r, er) in enumerate(zip(samples_row, eval_res)):
        rate = float(er["execute_rate"])
        rates[k] = rate
        if rate >= 1.0:
            z3_queries.append((k, int(r["num_params"]), decoded_toks[k], r["tokens"]))
    z3_ok: set[int] = set()
    if z3_queries:
        for (k, _, _, _), ok in zip(
            z3_queries, z3.verify_pairs([(n, c, t) for _, n, c, t in z3_queries])
        ):
            if ok:
                z3_ok.add(k)

    all_z = list(samples_z)
    all_zc = list(samples_zc)
    all_parts = list(samples_parts)
    all_masks = list(samples_mask)
    all_bins: list[int] = []
    all_toks = list(decoded_toks)
    all_nps = [int(r["num_params"]) for r in samples_row]
    spec_ids = [i for i in range(n_chosen) for _ in range(6)]

    for k, r in enumerate(samples_row):
        rate = float(rates[k])
        if k in z3_ok:
            b = 4 if len(decoded_toks[k]) <= len(r["tokens"]) else 3
        elif rate >= 0.60:
            b = 2  # spec-gaming / high-partial failure
        elif rate >= 0.25:
            b = 1
        else:
            b = 0
        all_bins.append(b)

    # Explicit anchors: bin 4 (canonical), bin 3 (Z3 bloat), bin 2 (near-miss spec-gaming negative)
    for i, r in enumerate(chosen):
        zc = z_cond_all[i]
        sp = parts_v3_all[i]
        pm = r["full_mask"].astype(np.float32)
        np_i = int(r["num_params"])

        all_z.append(zc)
        all_zc.append(zc)
        all_parts.append(sp)
        all_masks.append(pm)
        all_bins.append(4)
        all_toks.append(r["tokens"])
        all_nps.append(np_i)
        spec_ids.append(i)

        bloated = _make_verbose_z3_bloat(r["tokens"])
        if bloated is not None and (i % 3 == 0):
            all_z.append(zc + np_rng.normal(0.0, 0.12, size=(Z_DIM,)).astype(np.float32))
            all_zc.append(zc)
            all_parts.append(sp)
            all_masks.append(pm)
            all_bins.append(3)
            all_toks.append(bloated)
            all_nps.append(np_i)
            spec_ids.append(i)

        sg = _make_spec_gaming_variant(r["tokens"], np_i)
        if sg is not None and (i % 2 == 0):
            all_z.append(zc + np_rng.normal(0.0, 0.22, size=(Z_DIM,)).astype(np.float32))
            all_zc.append(zc)
            all_parts.append(sp)
            all_masks.append(pm)
            all_bins.append(2)
            all_toks.append(sg)
            all_nps.append(np_i)
            spec_ids.append(i)

    valid = [k for k, (t, n) in enumerate(zip(all_toks, all_nps)) if passes_stack_mask_v24(t, n)]
    return (
        {
            "z": np.stack([all_z[k] for k in valid], axis=0),
            "z_cond": np.stack([all_zc[k] for k in valid], axis=0),
            "parts": np.stack([all_parts[k] for k in valid], axis=0),
            "masks": np.stack([all_masks[k] for k in valid], axis=0),
            "bins": np.asarray([all_bins[k] for k in valid], dtype=np.int32),
            "spec_ids": np.asarray([spec_ids[k] for k in valid], dtype=np.int32),
        },
        z_cond_all,
    )


def _train_and_compare_value_critics(
    traj: dict[str, Any],
    v2_path: Path,
    out_path: Path,
    seed: int = 808,
) -> tuple[ValueExpertCaftV1, dict[str, Any]]:
    mx.random.seed(seed)
    np_rng = np.random.default_rng(seed)

    # Disjoint split by spec_id (85% train, 15% val) so no spec leaks across splits.
    unique_specs = np.unique(traj["spec_ids"])
    np_rng.shuffle(unique_specs)
    cut = int(0.85 * len(unique_specs))
    train_spec_set = set(unique_specs[:cut].tolist())
    tr_idx = np.where([int(s) in train_spec_set for s in traj["spec_ids"]])[0]
    val_idx = np.where([int(s) not in train_spec_set for s in traj["spec_ids"]])[0]

    bins_tr = traj["bins"][tr_idx]
    raw_counts = np.bincount(bins_tr, minlength=VALUE_BINS).astype(np.float32)
    inv_freq = np.where(raw_counts > 0.0, len(bins_tr) / (VALUE_BINS * raw_counts), 1.0)
    inv_freq = np.clip(inv_freq, 0.5, 4.0)
    w_tr = np.asarray([inv_freq[b] for b in bins_tr], dtype=np.float32)

    critic = ValueExpertCaftV1(
        z_dim=Z_DIM,
        hidden_dim=384,
        num_bins=VALUE_BINS,
        num_prog_slots=VALUE_CAFT_SLOTS,
        part_dim=VALUE_CAFT_PART_DIM,
    )
    opt = optim.AdamW(learning_rate=3.0e-4, weight_decay=1e-4)

    def loss_fn(
        model: ValueExpertCaftV1,
        zb: mx.array,
        zcb: mx.array,
        pb: mx.array,
        mb: mx.array,
        yb: mx.array,
        wb: mx.array,
    ) -> mx.array:
        logits, _sims, min_sim, mean_sim, _ = model.forward_with_grounding(zb, zcb, pb, mb)
        ce = nn.losses.cross_entropy(logits, yb, reduction="none") * wb
        ce_loss = mx.mean(ce)
        # CAFT anti-spec-gaming part grounding signal: +1 for Z3-proven (bins>=3), -1 for bin 0/2
        is_pos = (yb >= 3).astype(mx.float32)
        is_neg = ((yb == 0) | (yb == 2)).astype(mx.float32)
        g_label = is_pos - is_neg
        active_g = mx.maximum(is_pos, is_neg)
        sig_min = -nn.log_sigmoid(g_label * (6.0 * min_sim - 1.5)) * active_g
        sig_mean = -nn.log_sigmoid(g_label * (6.0 * mean_sim - 1.5)) * active_g
        return ce_loss + 0.25 * (mx.sum(sig_min) + mx.sum(sig_mean)) / mx.maximum(
            mx.sum(active_g), 1.0
        )

    loss_and_grad = nn.value_and_grad(critic, loss_fn)
    bs = 128
    for _epoch in range(18):
        perm = np_rng.permutation(len(tr_idx))
        for s in range(0, len(perm), bs):
            b_sel = perm[s : s + bs]
            idx = tr_idx[b_sel]
            _, grads = loss_and_grad(
                critic,
                mx.array(traj["z"][idx]),
                mx.array(traj["z_cond"][idx]),
                mx.array(traj["parts"][idx]),
                mx.array(traj["masks"][idx]),
                mx.array(traj["bins"][idx]),
                mx.array(w_tr[b_sel]),
            )
            opt.update(critic, grads)
            mx.eval(critic.parameters(), opt.state)

    _save_caft_value(critic, out_path)

    # Side-by-side held-out evaluation of value_expert_v2 vs value_expert_caft_v1 on exact same val_idx
    value_v2 = _load_value_safetensors(v2_path)
    vbins = traj["bins"][val_idx]

    def _score_critic_v2(m: ValueExpertV1) -> np.ndarray:
        out = []
        for s in range(0, len(val_idx), 256):
            b = val_idx[s : s + 256]
            probs = mx.softmax(m(mx.array(traj["z"][b]), mx.array(traj["z_cond"][b])), axis=-1)
            sc = mx.sum(probs * mx.array(VALUE_WEIGHTS), axis=-1)
            mx.eval(sc)
            out.append(np.asarray(sc.tolist(), dtype=np.float32))
        return np.concatenate(out, axis=0)

    def _score_critic_caft(
        m: ValueExpertCaftV1,
    ) -> tuple[np.ndarray, np.ndarray]:
        sc_out = []
        min_out = []
        for s in range(0, len(val_idx), 256):
            b = val_idx[s : s + 256]
            logits, _sims, min_sim, _mean_sim, _ = m.forward_with_grounding(
                mx.array(traj["z"][b]),
                mx.array(traj["z_cond"][b]),
                mx.array(traj["parts"][b]),
                mx.array(traj["masks"][b]),
            )
            probs = mx.softmax(logits, axis=-1)
            sc = mx.sum(probs * mx.array(VALUE_WEIGHTS), axis=-1)
            mx.eval(sc, min_sim)
            sc_out.append(np.asarray(sc.tolist(), dtype=np.float32))
            min_out.append(np.asarray(min_sim.tolist(), dtype=np.float32))
        return np.concatenate(sc_out, axis=0), np.concatenate(min_out, axis=0)

    v2_scores = _score_critic_v2(value_v2)
    caft_scores, caft_min_sims = _score_critic_caft(critic)

    def _metrics(scores: np.ndarray) -> dict[str, float]:
        sg_mask = (vbins >= 3) | (vbins == 2)
        auc_sg = (
            _auc_binary(scores[sg_mask], vbins[sg_mask] >= 3)
            if int(np.sum(vbins == 2)) >= 5 and int(np.sum(vbins >= 3)) >= 5
            else 0.5
        )
        return {
            "val_auc_z3_vs_rest": _auc_binary(scores, vbins >= 3),
            "val_auc_z3_vs_spec_gaming": auc_sg,
            "val_spearman_quality": _spearman_corr(scores, VALUE_WEIGHTS[vbins]),
        }

    pos_g = float(np.mean(caft_min_sims[vbins >= 3])) if np.any(vbins >= 3) else 0.0
    neg_g = (
        float(np.mean(caft_min_sims[(vbins == 0) | (vbins == 2)]))
        if np.any((vbins == 0) | (vbins == 2))
        else 0.0
    )

    info = {
        "val_size": len(val_idx),
        "val_bin_counts": {str(b): int(np.sum(vbins == b)) for b in range(VALUE_BINS)},
        "value_expert_v2": _metrics(v2_scores),
        "value_expert_caft_v1": {
            **_metrics(caft_scores),
            "mean_min_part_sim_z3": round(pos_g, 4),
            "mean_min_part_sim_fail_or_sg": round(neg_g, 4),
            "grounding_inactivation_gap": round(pos_g - neg_g, 4),
        },
    }
    return critic, info


def _eval_flow_value_top4_caft(
    decoder: Any,
    enc_v3: SpecEncoderV2,
    flow: LatentFlowV1,
    critic_v2: ValueExpertV1,
    critic_caft: ValueExpertCaftV1,
    rows: list[dict[str, Any]],
    probes: dict[str, list[list[int]]],
    oracle: OracleClient,
    z3: BatchZ3Verifier,
    limit: int = 500,
    n_flow: int = 16,
    top_k: int = 4,
) -> dict[str, dict[str, Any]]:
    subset = rows[:limit]
    zcs, parts_all = _encoder_v2_with_parts(enc_v3, subset)

    v2_items: list[tuple[int, dict[str, Any]]] = []
    caft_items: list[tuple[int, dict[str, Any]]] = []

    for row_idx, r in enumerate(subset):
        zc = zcs[row_idx]
        props = flow.sample_latents(zc, n_samples=n_flow, seed=900 + row_idx)
        zc_rep = mx.array(np.repeat(zc[None, :], n_flow, axis=0))
        sp_rep = mx.array(np.repeat(parts_all[row_idx : row_idx + 1], n_flow, axis=0))
        pm_rep = mx.array(np.repeat(r["full_mask"][None, :].astype(np.float32), n_flow, axis=0))

        p2 = mx.softmax(critic_v2(mx.array(props), zc_rep), axis=-1)
        s2 = mx.sum(p2 * mx.array(VALUE_WEIGHTS), axis=-1)

        lc, _, _, _, _ = critic_caft.forward_with_grounding(mx.array(props), zc_rep, sp_rep, pm_rep)
        pc = mx.softmax(lc, axis=-1)
        sc = mx.sum(pc * mx.array(VALUE_WEIGHTS), axis=-1)
        mx.eval(s2, sc)

        rank_v2 = np.argsort(-np.asarray(s2.tolist(), dtype=np.float32))[:top_k]
        rank_caft = np.argsort(-np.asarray(sc.tolist(), dtype=np.float32))[:top_k]

        np_ = int(r["num_params"])
        cases = [{"args": a, "expect_i32": int(y)} for a, y in zip(probes[str(np_)], r["outputs"])]
        for s_tok in decoder.decode_batch_masked(mx.array(props[rank_v2]), np_, temperature=0.0):
            v2_items.append((row_idx, {"num_params": np_, "tokens": s_tok, "cases": cases}))
        for s_tok in decoder.decode_batch_masked(mx.array(props[rank_caft]), np_, temperature=0.0):
            caft_items.append((row_idx, {"num_params": np_, "tokens": s_tok, "cases": cases}))

    def _finish(items: list[tuple[int, dict[str, Any]]]) -> dict[str, Any]:
        res_all = oracle.eval_tokens_batch([it for _, it in items])
        passed_rows: set[int] = set()
        z3_q: list[tuple[int, int, list[int], list[int]]] = []
        for (row_idx, it), er in zip(items, res_all):
            if float(er["execute_rate"]) >= 1.0:
                passed_rows.add(row_idx)
                z3_q.append((row_idx, it["num_params"], it["tokens"], subset[row_idx]["tokens"]))
        z3_pass = 0
        if z3_q:
            verdicts = z3.verify_pairs([(n, c, t) for _, n, c, t in z3_q])
            z3_pass = len({row_idx for (row_idx, _, _, _), ok in zip(z3_q, verdicts) if ok})
        n = max(1, len(subset))
        return {
            "programs": len(subset),
            "oracle_budget_per_task": top_k,
            "exact_pass": len(passed_rows),
            "exact_rate": round(len(passed_rows) / n, 4),
            "z3_exact": z3_pass,
            "z3_rate": round(z3_pass / n, 4),
        }

    return {
        "flow16_v1_value_v2_dec3": _finish(v2_items),
        "flow16_v1_value_caft_v1_dec3": _finish(caft_items),
    }


def _emit_parity_fixture(
    enc_caft: SpecEncoderCaftV1,
    critic_caft: ValueExpertCaftV1,
    out_path: Path,
) -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        _emit_parity_fixture_impl(enc_caft, critic_caft, out_path)
    finally:
        mx.set_default_device(prev_dev)


def _emit_parity_fixture_impl(
    enc_caft: SpecEncoderCaftV1,
    critic_caft: ValueExpertCaftV1,
    out_path: Path,
) -> None:
    specs = [
        ("add_2", 2, [([1, 2], 3), ([40, 2], 42), ([-1, 1], 0), ([10, 20], 30)]),
        ("sub_2", 2, [([5, 2], 3), ([10, 15], -5), ([0, 0], 0), ([-4, -6], 2)]),
    ]
    entries = []
    for label, np_val, cases in specs:
        feats, mask = encode_spec_pairs(np_val, cases)
        z_mx, s_sub = enc_caft.forward_with_parts(
            mx.array(feats[None, ...]),
            mx.array(mask[None, ...]),
            mx.array([np_val], dtype=mx.int32),
        )
        mx.eval(z_mx, s_sub)
        n_active = len(cases)
        z_cond = z_mx[0].tolist()
        parts = s_sub[0, :n_active, :]

        z_bad = mx.array(-np.asarray(z_cond, dtype=np.float32) * 0.8)[None, :]
        l_good, sims_g, _, _, alpha_g = critic_caft.forward_with_grounding(
            z_mx,
            z_mx,
            parts[None, ...],
            mx.ones((1, n_active), dtype=mx.float32),
        )
        l_bad, sims_b, _, _, _ = critic_caft.forward_with_grounding(
            z_bad,
            z_mx,
            parts[None, ...],
            mx.ones((1, n_active), dtype=mx.float32),
        )
        p_good = mx.softmax(l_good, axis=-1)
        p_bad = mx.softmax(l_bad, axis=-1)
        ev_good = mx.sum(p_good * mx.array(VALUE_WEIGHTS), axis=-1)
        ev_bad = mx.sum(p_bad * mx.array(VALUE_WEIGHTS), axis=-1)
        mx.eval(p_good, p_bad, ev_good, ev_bad, sims_g, sims_b, alpha_g)

        entries.append(
            {
                "name": label,
                "num_params": np_val,
                "cases": [{"args": a, "expect_i32": y} for a, y in cases],
                "z_whole": [round(float(v), 6) for v in z_cond],
                "parts_head": [[round(float(v), 6) for v in row[:8]] for row in parts.tolist()],
                "matched_value": {
                    "probs": [round(float(v), 6) for v in p_good[0].tolist()],
                    "expected_value": round(float(ev_good[0].item()), 6),
                    "grounding_sims": [round(float(v), 6) for v in sims_g[0].tolist()],
                    "attention_weights": [
                        [round(float(x), 6) for x in r] for r in alpha_g[0].tolist()
                    ],
                },
                "mismatched_value": {
                    "z_candidate": [round(float(v), 6) for v in z_bad[0].tolist()],
                    "probs": [round(float(v), 6) for v in p_bad[0].tolist()],
                    "expected_value": round(float(ev_bad[0].item()), 6),
                    "grounding_sims": [round(float(v), 6) for v in sims_b[0].tolist()],
                },
            }
        )
    out_path.write_text(json.dumps({"schema_version": 1, "specs": entries}, indent=2) + "\n")


def main() -> None:
    t0 = time.perf_counter()
    root = repo_root()
    models = root / "models"
    results_dir = root / "benchmarks" / "results"
    fixtures_dir = root / "benchmarks" / "fixtures"
    results_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    mx.set_default_device(mx.gpu)
    print(f"MLX default device: {mx.default_device()}", flush=True)

    probes, train_rows, _corpus_val, _ds_val, test_rows, _split_stats = prepare_datasets(
        root, seed=42, corpus_val_size=500
    )
    enc_v3 = load_encoder_safetensors(str(models / "spec_encoder_v3.safetensors"))
    assert isinstance(enc_v3, SpecEncoderV2)
    decoder_v3 = load_decoder_safetensors(str(models / "decoder_v3.safetensors"))
    flow_v1 = _load_flow_safetensors(models / "latent_flow_v1.safetensors")
    value_v2 = _load_value_safetensors(models / "value_expert_v2.safetensors")

    enc_caft_path = models / "spec_encoder_caft_v1.safetensors"
    print("Training spec_encoder_caft_v1 (hierarchical SigLIP part+whole alignment)...", flush=True)
    enc_caft = _train_spec_encoder_caft(
        train_rows, models / "spec_encoder_v3.safetensors", enc_caft_path
    )

    oracle = OracleClient()
    z3 = BatchZ3Verifier()
    try:
        print("Collecting online RECAP + explicit spec-gaming trajectories...", flush=True)
        traj, _ = _collect_caft_trajectories(
            train_rows, probes, enc_v3, decoder_v3, flow_v1, oracle, z3
        )
        bin_counts = {str(b): int(np.sum(traj["bins"] == b)) for b in range(VALUE_BINS)}
        print(f"CAFT trajectories: {len(traj['bins'])}, bin_counts={bin_counts}", flush=True)

        val_caft_path = models / "value_expert_caft_v1.safetensors"
        print("Training value_expert_caft_v1 (CAFT AttnPool + SigLIP grounding)...", flush=True)
        critic_caft, val_comp = _train_and_compare_value_critics(
            traj, models / "value_expert_v2.safetensors", val_caft_path
        )
        print(f"Validation critic comparison: {val_comp}", flush=True)

        print(
            "Evaluating SpecEncoder v3 vs CAFT v1 & Flow top-4 on held-out test (500)...",
            flush=True,
        )
        zero_adv = np.zeros((Z_DIM,), dtype=np.float32)
        enc_v3_test = _eval_decoder_with_adv(
            decoder_v3, zero_adv, enc_v3, test_rows, probes, oracle, z3
        )
        enc_caft_test = _eval_decoder_with_adv(
            decoder_v3, zero_adv, enc_caft, test_rows, probes, oracle, z3
        )
        flow_top4_comp = _eval_flow_value_top4_caft(
            decoder_v3, enc_v3, flow_v1, value_v2, critic_caft, test_rows, probes, oracle, z3
        )
    finally:
        oracle.close()

    parity_path = fixtures_dir / "caft_v1_parity.json"
    _emit_parity_fixture(enc_caft, critic_caft, parity_path)

    promote_enc = bool(
        enc_caft_test["smc_top8_z3_rate"] > enc_v3_test["smc_top8_z3_rate"]
        and enc_caft_test["greedy_z3_rate"] >= enc_v3_test["greedy_z3_rate"] - 0.005
    )
    v2_m = val_comp["value_expert_v2"]
    caft_m = val_comp["value_expert_caft_v1"]
    promote_val = bool(
        caft_m["val_auc_z3_vs_rest"] > v2_m["val_auc_z3_vs_rest"]
        and flow_top4_comp["flow16_v1_value_caft_v1_dec3"]["z3_rate"]
        >= flow_top4_comp["flow16_v1_value_v2_dec3"]["z3_rate"]
    )

    out = {
        "schema_version": 1,
        "dataset": {
            "trajectories": len(traj["bins"]),
            "bin_counts": bin_counts,
            "heldout_test_programs": 500,
        },
        "models": {
            "spec_encoder_caft_v1": str(enc_caft_path.resolve().relative_to(root)),
            "value_expert_caft_v1": str(val_caft_path.resolve().relative_to(root)),
            "parity_fixture": str(parity_path.resolve().relative_to(root)),
        },
        "validation_critic_comparison": val_comp,
        "heldout_test_500": {
            "spec_encoder_v3_with_dec3": enc_v3_test,
            "spec_encoder_caft_v1_with_dec3": enc_caft_test,
            **flow_top4_comp,
        },
        "promotion": {
            "promote_spec_encoder_caft_v1": promote_enc,
            "promote_value_caft_v1": promote_val,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_json = results_dir / "caft_v1_results.json"
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
