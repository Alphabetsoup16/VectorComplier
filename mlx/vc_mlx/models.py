"""Canonical MLX neural architectures shared across training and parity scripts."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from model import PAIR_FEAT_DIM, TransformerBlock, gelu_tanh
from vocab import MAX_TOKEN_PARAMS, PAD_ID, VOCAB_SIZE

Z_DIM = 256
PROG_FINE_SLOTS = 8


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
