"""Canonical MLX neural architectures shared across training and parity scripts."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from model import PAIR_FEAT_DIM, TransformerBlock, gelu_tanh
from vocab import MAX_TOKEN_PARAMS, PAD_ID, VOCAB_SIZE

from .metrics import time_sin_cos_np

Z_DIM = 256
VALUE_BINS = 5
VALUE_WEIGHTS = np.asarray([0.0, 0.25, 0.45, 0.85, 1.0], dtype=np.float32)

PROG_FINE_SLOTS = 8
VALUE_CAFT_SLOTS = 8
VALUE_CAFT_PART_DIM = 64


class ValueExpertV1(nn.Module):
    """5-bin distributional critic over `(z, z_cond, |z - z_cond|)`."""

    def __init__(self, z_dim: int = Z_DIM, hidden_dim: int = 256, num_bins: int = VALUE_BINS):
        super().__init__()
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim
        self.num_bins = num_bins
        self.fc1 = nn.Linear(z_dim * 3, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_bins)

    def __call__(self, z: mx.array, z_cond: mx.array) -> mx.array:
        x = mx.concatenate([z, z_cond, mx.abs(z - z_cond)], axis=-1)
        h = nn.gelu_approx(self.ln1(self.fc1(x)))
        h = nn.gelu_approx(self.ln2(self.fc2(h)))
        return self.head(h)


class LatentFlowV1(nn.Module):
    """Conditional Rectified Flow velocity network `v_theta(z_t, z_cond, t)`."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        t_dim: int = 16,
        hidden_dim: int = 384,
        n_steps: int = 8,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.t_dim = t_dim
        self.hidden_dim = hidden_dim
        self.n_steps = n_steps
        in_dim = z_dim * 2 + t_dim
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.res1_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.res1_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.res2_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.res2_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, z_dim)

    def __call__(self, z_t: mx.array, z_cond: mx.array, t_emb: mx.array) -> mx.array:
        x = mx.concatenate([z_t, z_cond, t_emb], axis=-1)
        h = nn.gelu_approx(self.in_proj(x))
        h = h + self.res1_fc2(nn.gelu_approx(self.res1_fc1(self.ln1(h))))
        h = h + self.res2_fc2(nn.gelu_approx(self.res2_fc1(self.ln2(h))))
        return self.out_proj(self.out_ln(h))

    def sample_latents(
        self,
        z_cond_1d: np.ndarray,
        n_samples: int = 16,
        steps: int | None = None,
        seed: int = 0,
    ) -> np.ndarray:
        n_steps = int(steps or self.n_steps)
        dt = 1.0 / float(n_steps)
        rng = np.random.default_rng(seed)
        z = rng.normal(0.0, 0.35, size=(n_samples, self.z_dim)).astype(np.float32)
        z[0] = 0.0
        z_c = mx.array(np.repeat(z_cond_1d[None, :], n_samples, axis=0))
        z_mx = mx.array(z)
        for step in range(n_steps):
            t_arr = np.full((n_samples,), step * dt, dtype=np.float32)
            t_emb = mx.array(time_sin_cos_np(t_arr, self.t_dim))
            v = self(z_mx, z_c, t_emb)
            z_mx = z_mx + dt * v
        mx.eval(z_mx)
        return np.asarray(z_mx.tolist(), dtype=np.float32)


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
        pair_feats: mx.array,
        pair_mask: mx.array,
        num_params: mx.array,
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

    def __init__(
        self,
        z_dim: int = Z_DIM,
        n_slots: int = PROG_FINE_SLOTS,
        max_seq_len: int = 24,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.n_slots = n_slots
        self.tok_emb = nn.Embedding(VOCAB_SIZE, z_dim)
        self.pos_emb = nn.Embedding(max_seq_len, z_dim)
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

        span_len = t // self.n_slots
        h_spans = h.reshape(b, self.n_slots, span_len, self.z_dim)
        m_spans = active.reshape(b, self.n_slots, span_len, 1)
        denom_s = mx.maximum(m_spans.sum(axis=2), 1.0)
        p_fine = self.fine_ln((h_spans * m_spans).sum(axis=2) / denom_s)

        m_all = active[..., None]
        p_coarse = self.coarse_ln((h * m_all).sum(axis=1) / mx.maximum(m_all.sum(axis=1), 1.0))
        return p_coarse, p_fine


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
        z: mx.array,
        z_cond: mx.array,
        spec_parts: mx.array,
        pair_mask: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        b, _k, _ = spec_parts.shape
        raw_slots = gelu_tanh(self.prog_parts_proj(z)).reshape(
            b, self.num_prog_slots, self.part_dim
        )
        p_fine = self.prog_parts_ln(raw_slots)

        q_k = self.spec_q_ln(gelu_tanh(self.spec_q_proj(spec_parts)))
        scale = 1.0 / float(np.sqrt(self.part_dim))
        attn_logits = (q_k @ p_fine.transpose(0, 2, 1)) * scale
        alpha = mx.softmax(attn_logits, axis=-1)
        p_tg = alpha @ p_fine

        dot = mx.sum(p_tg * q_k, axis=-1)
        nq = mx.sqrt(mx.maximum(mx.sum(q_k * q_k, axis=-1), 1e-12))
        ntg = mx.sqrt(mx.maximum(mx.sum(p_tg * p_tg, axis=-1), 1e-12))
        sims = dot / mx.maximum(nq * ntg, 1e-8)

        m_f = pair_mask.astype(mx.float32)
        count = mx.maximum(mx.sum(m_f, axis=1), 1.0)
        mean_sim = mx.sum(sims * m_f, axis=1) / count

        sims_for_min = mx.where(m_f > 0.5, sims, mx.full(sims.shape, 1e9, dtype=sims.dtype))
        min_idx = mx.argmin(sims_for_min, axis=1)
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
