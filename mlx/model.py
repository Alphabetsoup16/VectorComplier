"""Apple Silicon MLX models: SpecEncoder + LatentProgramTransformer.

Tensor names, LayerNorm epsilon (1e-5), GELU approximation, and metadata keys in
``LatentProgramTransformer`` match ``crates/vc-bridge/src/transformer.rs`` 1:1 so
exported ``.safetensors`` checkpoints decode identically in pure Rust and MLX.
"""
from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from vocab import BOS_ID, EMBEDDING_DIM, MAX_TOKEN_PARAMS, PAD_ID, RETURN_ID, VOCAB_SIZE, StackMaskState

MAX_SEQ_LEN = 16
MAX_SPEC_PAIRS = 16
PAIR_FEAT_DIM = 41


def gelu_tanh(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def _scalar_features(v: int) -> list[float]:
    sign = 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)
    slog = sign * math.log1p(abs(v)) / 22.0
    small = max(-2.0, min(2.0, v / 50.0))
    bits = [float((v >> b) & 1) for b in range(8)]
    return [sign, slog, small, *bits]


def encode_spec_pairs(
    num_params: int,
    cases: list[tuple[list[int], int]],
    max_pairs: int = MAX_SPEC_PAIRS,
) -> tuple[np.ndarray, np.ndarray]:
    """Featurize up to ``max_pairs`` (args, expect_i32) pairs into (feats, mask)."""
    feats = np.zeros((max_pairs, PAIR_FEAT_DIM), dtype=np.float32)
    mask = np.zeros((max_pairs,), dtype=np.float32)
    has_p0 = 1.0 if num_params >= 1 else 0.0
    has_p1 = 1.0 if num_params >= 2 else 0.0

    for idx, (args, y) in enumerate(cases[:max_pairs]):
        a = int(args[0]) if len(args) >= 1 else 0
        b = int(args[1]) if len(args) >= 2 else 0
        yi = int(y)
        rel = [
            float(yi == a),
            float(yi == b),
            float(yi == 0),
            float(a < b),
            float(a == b),
            float(yi < 0),
        ]
        row = [*_scalar_features(a), *_scalar_features(b), *_scalar_features(yi), *rel, has_p0, has_p1]
        feats[idx] = np.asarray(row, dtype=np.float32)
        mask[idx] = 1.0
    return feats, mask


class SpecEncoder(nn.Module):
    """Permutation-invariant DeepSets encoder mapping I/O examples -> z in R^256."""

    def __init__(self, z_dim: int = EMBEDDING_DIM, hidden: int = 256, max_params: int = MAX_TOKEN_PARAMS) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.pair_fc1 = nn.Linear(PAIR_FEAT_DIM, 128)
        self.pair_fc2 = nn.Linear(128, hidden)
        self.pair_fc3 = nn.Linear(hidden, hidden)
        self.param_emb = nn.Embedding(max_params + 1, hidden)
        self.out_fc1 = nn.Linear(hidden * 3, hidden)
        self.out_ln1 = nn.LayerNorm(hidden, eps=1e-5)
        self.out_fc2 = nn.Linear(hidden, z_dim)
        self.out_ln2 = nn.LayerNorm(z_dim, eps=1e-5)

    def __call__(
        self,
        pair_feats: mx.array,  # [B, K, PAIR_FEAT_DIM]
        pair_mask: mx.array,   # [B, K]
        num_params: mx.array,  # [B]
    ) -> mx.array:
        h = gelu_tanh(self.pair_fc1(pair_feats))
        h = gelu_tanh(self.pair_fc2(h))
        h = self.pair_fc3(h)

        m = pair_mask[..., None]
        denom = mx.maximum(m.sum(axis=1), 1.0)
        mean_pool = (h * m).sum(axis=1) / denom

        very_neg = mx.full(h.shape, -1e9, dtype=h.dtype)
        h_masked = mx.where(m > 0.5, h, very_neg)
        max_pool = h_masked.max(axis=1)

        p_emb = self.param_emb(num_params)
        cat = mx.concatenate([mean_pool, max_pool, p_emb], axis=-1)
        z = self.out_ln1(gelu_tanh(self.out_fc1(cat)))
        z = self.out_ln2(self.out_fc2(z))
        return z


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def __call__(self, x: mx.array, causal_mask: mx.array) -> mx.array:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h)
        q, k, v = mx.split(qkv, 3, axis=-1)

        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(0, 1, 3, 2)) * scale
        scores = scores + causal_mask[:T, :T]
        attn = mx.softmax(scores, axis=-1)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.out_proj(out)

        h2 = self.ln2(x)
        x = x + self.fc2(gelu_tanh(self.fc1(h2)))
        return x


class IREncoder(nn.Module):
    """Sequence encoder mapping ground-truth Program IR tokens -> z_prog in R^256 (training VAE)."""

    def __init__(
        self,
        z_dim: int = EMBEDDING_DIM,
        vocab_size: int = VOCAB_SIZE,
        max_seq_len: int = MAX_SEQ_LEN,
        d_model: int = 128,
        max_params: int = MAX_TOKEN_PARAMS,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.param_emb = nn.Embedding(max_params + 1, d_model)
        self.blk1 = TransformerBlock(d_model, 4, 256)
        self.blk2 = TransformerBlock(d_model, 4, 256)
        self.fc = nn.Linear(d_model * 2, z_dim)
        self.ln = nn.LayerNorm(z_dim, eps=1e-5)

    def __call__(self, tgt_tokens: mx.array, num_params: mx.array) -> mx.array:
        B, L = tgt_tokens.shape
        pos = self.pos_emb(mx.arange(L))[None, :, :]
        x = self.tok_emb(tgt_tokens) + pos + self.param_emb(num_params)[:, None, :]
        # Bidirectional mask over non-pad tokens
        pad_mask = (tgt_tokens == PAD_ID).astype(mx.float32)[:, None, None, :] * -1e9
        h = self.blk1(x, mx.zeros((L, L), dtype=mx.float32))
        h = self.blk2(h, mx.zeros((L, L), dtype=mx.float32))
        valid = (tgt_tokens != PAD_ID).astype(mx.float32)[..., None]
        mean_h = (h * valid).sum(axis=1) / mx.maximum(valid.sum(axis=1), 1.0)
        very_neg = mx.full(h.shape, -1e9, dtype=h.dtype)
        max_h = mx.where(valid > 0.5, h, very_neg).max(axis=1)
        _ = pad_mask
        return self.ln(self.fc(mx.concatenate([mean_h, max_h], axis=-1)))


class LatentProgramTransformer(nn.Module):
    """Causal Transformer conditioned on z in R^256 + num_params."""

    def __init__(
        self,
        z_dim: int = EMBEDDING_DIM,
        vocab_size: int = VOCAB_SIZE,
        max_seq_len: int = MAX_SEQ_LEN,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 256,
        max_params: int = MAX_TOKEN_PARAMS,
    ) -> None:
        super().__init__()
        self.cfg = {
            "arch": "latent_program_transformer_v1",
            "z_dim": z_dim,
            "vocab_size": vocab_size,
            "max_seq_len": max_seq_len,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "max_params": max_params,
        }
        self.z_proj = nn.Linear(z_dim, d_model)
        self.param_emb = nn.Embedding(max_params + 1, d_model)
        self.z_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len + 1, d_model)
        self.blocks = [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def _causal_mask(self, T: int) -> mx.array:
        m = mx.triu(mx.full((T, T), -1e9, dtype=mx.float32), k=1)
        return m

    def forward_logits(
        self,
        z: mx.array,           # [B, z_dim]
        num_params: mx.array,  # [B]
        input_tokens: mx.array, # [B, L] (starts with BOS_ID)
    ) -> mx.array:
        """Return logits [B, L, vocab_size] aligned with target tokens."""
        B, L = input_tokens.shape
        z_tok = self.z_ln(self.z_proj(z) + self.param_emb(num_params))[:, None, :]
        tok_e = self.tok_emb(input_tokens)
        seq = mx.concatenate([z_tok, tok_e], axis=1)  # [B, L+1, D]

        T = seq.shape[1]
        pos = self.pos_emb(mx.arange(T))[None, :, :]
        x = seq + pos
        mask = self._causal_mask(T)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.ln_f(x)
        return self.lm_head(x[:, 1:, :])

    def decode_batch_masked(
        self,
        z: mx.array,          # [B, z_dim]
        num_params: int,
        *,
        temperature: float = 0.0,
    ) -> list[list[int]]:
        """Autoregressive stack-masked batch decoding (greedy when temperature == 0)."""
        B = int(z.shape[0])
        max_len = int(self.cfg["max_seq_len"])
        p_arr = mx.full((B,), num_params, dtype=mx.int32)
        states = [StackMaskState(num_params, max_len) for _ in range(B)]
        seq = mx.full((B, 1), BOS_ID, dtype=mx.int32)
        out_tokens: list[list[int]] = [[] for _ in range(B)]

        for _step in range(max_len):
            logits = self.forward_logits(z, p_arr, seq)[:, -1, :]  # [B, VOCAB_SIZE]
            masks_np = np.zeros((B, VOCAB_SIZE), dtype=np.float32)
            for b, st in enumerate(states):
                if st.is_finished():
                    masks_np[b, PAD_ID] = 0.0
                    for k in range(VOCAB_SIZE):
                        if k != PAD_ID:
                            masks_np[b, k] = -1e9
                else:
                    vm = st.valid_mask()
                    for k, ok in enumerate(vm):
                        masks_np[b, k] = 0.0 if ok else -1e9
            masked_logits = logits + mx.array(masks_np)
            if temperature <= 0.0:
                next_ids = mx.argmax(masked_logits, axis=-1)
            else:
                next_ids = mx.random.categorical(masked_logits / temperature)
            mx.eval(next_ids)
            next_list = next_ids.tolist()

            all_done = True
            for b, tid in enumerate(next_list):
                st = states[b]
                if not st.is_finished():
                    out_tokens[b].append(int(tid))
                    st.step(int(tid))
                if not st.is_finished():
                    all_done = False

            if all_done:
                break
            seq = mx.concatenate([seq, next_ids[:, None].astype(mx.int32)], axis=1)

        return out_tokens


def _flatten_params(tree: Any, prefix: str = "") -> dict[str, mx.array]:
    flat: dict[str, mx.array] = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            name = f"{prefix}.{k}" if prefix else str(k)
            flat.update(_flatten_params(v, name))
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            name = f"{prefix}.{i}" if prefix else str(i)
            flat.update(_flatten_params(v, name))
    elif isinstance(tree, mx.array):
        flat[prefix] = tree.astype(mx.float32)
    return flat


def save_decoder_safetensors(model: LatentProgramTransformer, path: str) -> None:
    flat = _flatten_params(model.parameters())
    mx.eval(*flat.values())
    meta = {k: str(v) for k, v in model.cfg.items()}
    mx.save_safetensors(path, flat, metadata=meta)


def load_decoder_safetensors(path: str) -> LatentProgramTransformer:
    weights, meta = mx.load(path, return_metadata=True)
    model = LatentProgramTransformer(
        z_dim=int(meta["z_dim"]),
        vocab_size=int(meta["vocab_size"]),
        max_seq_len=int(meta["max_seq_len"]),
        d_model=int(meta["d_model"]),
        n_heads=int(meta["n_heads"]),
        n_layers=int(meta["n_layers"]),
        d_ff=int(meta["d_ff"]),
        max_params=int(meta["max_params"]),
    )
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    return model


def save_encoder_safetensors(encoder: SpecEncoder, path: str) -> None:
    flat = _flatten_params(encoder.parameters())
    mx.eval(*flat.values())
    meta = {"arch": "spec_encoder_v1", "z_dim": str(encoder.z_dim)}
    mx.save_safetensors(path, flat, metadata=meta)


def load_encoder_safetensors(path: str) -> SpecEncoder:
    weights, meta = mx.load(path, return_metadata=True)
    enc = SpecEncoder(z_dim=int(meta["z_dim"]))
    enc.load_weights(list(weights.items()))
    mx.eval(enc.parameters())
    return enc
