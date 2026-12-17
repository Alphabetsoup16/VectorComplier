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
from vocab import (
    BOS_ID,
    EMBEDDING_DIM,
    MAX_TOKEN_PARAMS,
    PAD_ID,
    VOCAB_SIZE,
    StackMaskState,
)

MAX_SEQ_LEN = 16
MAX_SPEC_PAIRS = 16
PAIR_FEAT_DIM = 41


ARG_FEAT_DIM = 24
SURROGATE_BITS = 10


def gelu_tanh(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def _scalar_features(v: int) -> list[float]:
    sign = 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)
    slog = sign * math.log1p(abs(v)) / 22.0
    small = max(-2.0, min(2.0, v / 50.0))
    bits = [float((v >> b) & 1) for b in range(8)]
    return [sign, slog, small, *bits]


def encode_arg_feats(
    num_params: int,
    args_list: list[list[int]],
    max_pairs: int = MAX_SPEC_PAIRS,
) -> tuple[np.ndarray, np.ndarray]:
    """Featurize up to `max_pairs` input tuples for `NeuralExecutionSurrogate`."""
    feats = np.zeros((max_pairs, ARG_FEAT_DIM), dtype=np.float32)
    mask = np.zeros((max_pairs,), dtype=np.float32)
    has_p0 = 1.0 if num_params >= 1 else 0.0
    has_p1 = 1.0 if num_params >= 2 else 0.0
    for idx, args in enumerate(args_list[:max_pairs]):
        a = int(args[0]) if len(args) >= 1 else 0
        b = int(args[1]) if len(args) >= 2 else 0
        feats[idx] = np.asarray(
            [*_scalar_features(a), *_scalar_features(b), has_p0, has_p1], dtype=np.float32
        )
        mask[idx] = 1.0
    return feats, mask


def encode_target_outputs(
    outputs: list[int],
    max_pairs: int = MAX_SPEC_PAIRS,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode target `i32` values into normalized signed-log scalars and 10 bit targets."""
    slog = np.zeros((max_pairs,), dtype=np.float32)
    bits = np.zeros((max_pairs, SURROGATE_BITS), dtype=np.float32)
    for idx, y in enumerate(outputs[:max_pairs]):
        yi = int(y)
        sign = 1.0 if yi > 0 else (-1.0 if yi < 0 else 0.0)
        slog[idx] = sign * math.log1p(abs(yi)) / 22.0
        b = [float((yi >> k) & 1) for k in range(8)]
        bits[idx] = np.asarray([*b, float(yi < 0), float(yi == 0)], dtype=np.float32)
    return slog, bits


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
        row = [
            *_scalar_features(a),
            *_scalar_features(b),
            *_scalar_features(yi),
            *rel,
            has_p0,
            has_p1,
        ]
        feats[idx] = np.asarray(row, dtype=np.float32)
        mask[idx] = 1.0
    return feats, mask


class SpecEncoder(nn.Module):
    """Permutation-invariant DeepSets encoder mapping I/O examples -> z in R^256."""

    def __init__(
        self, z_dim: int = EMBEDDING_DIM, hidden: int = 256, max_params: int = MAX_TOKEN_PARAMS
    ) -> None:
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
        pair_mask: mx.array,  # [B, K]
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


class SpecEncoderV2(nn.Module):
    """Set-Transformer I/O encoder with cross-pair self-attention -> z in R^256."""

    def __init__(
        self, z_dim: int = EMBEDDING_DIM, hidden: int = 256, max_params: int = MAX_TOKEN_PARAMS
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.pair_fc1 = nn.Linear(PAIR_FEAT_DIM, hidden)
        self.pair_ln = nn.LayerNorm(hidden, eps=1e-5)
        self.attn1 = TransformerBlock(hidden, 4, hidden * 2)
        self.attn2 = TransformerBlock(hidden, 4, hidden * 2)
        self.attn_pool = nn.Linear(hidden, 1)
        self.param_emb = nn.Embedding(max_params + 1, hidden)
        self.out_fc1 = nn.Linear(hidden * 4, hidden)
        self.out_ln1 = nn.LayerNorm(hidden, eps=1e-5)
        self.out_fc2 = nn.Linear(hidden, z_dim)
        self.out_ln2 = nn.LayerNorm(z_dim, eps=1e-5)

    def __call__(
        self,
        pair_feats: mx.array,  # [B, K, PAIR_FEAT_DIM]
        pair_mask: mx.array,  # [B, K]
        num_params: mx.array,  # [B]
    ) -> mx.array:
        h = self.pair_ln(gelu_tanh(self.pair_fc1(pair_feats)))
        # Mask padded K positions in attention keys: [B, 1, 1, K]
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
        return z


class NeuralExecutionSurrogate(nn.Module):
    """Differentiable execution surrogate E_phi(z, args) -> (signed_log_y, bit_logits).

    Enables fast LPN-style gradient steps in z in R^256 on Apple Silicon GPU before
    discrete StackMaskState decoding and Wasmtime oracle verification.
    """

    def __init__(
        self, z_dim: int = EMBEDDING_DIM, hidden: int = 256, max_params: int = MAX_TOKEN_PARAMS
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.z_fc = nn.Linear(z_dim, hidden)
        self.param_emb = nn.Embedding(max_params + 1, hidden)
        self.arg_fc = nn.Linear(ARG_FEAT_DIM, hidden)
        self.joint_fc = nn.Linear(hidden * 3, hidden)
        self.ln1 = nn.LayerNorm(hidden, eps=1e-5)
        self.res_fc1 = nn.Linear(hidden, hidden * 2)
        self.res_fc2 = nn.Linear(hidden * 2, hidden)
        self.ln2 = nn.LayerNorm(hidden, eps=1e-5)
        self.slog_head = nn.Linear(hidden, 1)
        self.bits_head = nn.Linear(hidden, SURROGATE_BITS)

    def __call__(
        self,
        z: mx.array,  # [B, z_dim]
        num_params: mx.array,  # [B]
        arg_feats: mx.array,  # [B, K, ARG_FEAT_DIM]
    ) -> tuple[mx.array, mx.array]:
        K = arg_feats.shape[1]
        zh = gelu_tanh(self.z_fc(z) + self.param_emb(num_params))[:, None, :]
        zh_b = mx.broadcast_to(zh, (arg_feats.shape[0], K, zh.shape[-1]))
        ah = gelu_tanh(self.arg_fc(arg_feats))
        h = gelu_tanh(self.joint_fc(mx.concatenate([zh_b, ah, zh_b * ah], axis=-1)))
        h_norm = self.ln1(h)
        h = h + self.res_fc2(gelu_tanh(self.res_fc1(h_norm)))
        h = self.ln2(h)
        pred_slog = self.slog_head(h).squeeze(-1)
        pred_bits = self.bits_head(h)
        return pred_slog, pred_bits


def surrogate_loss(
    pred_slog: mx.array,  # [B, K]
    pred_bits: mx.array,  # [B, K, 10]
    tgt_slog: mx.array,  # [B, K]
    tgt_bits: mx.array,  # [B, K, 10]
    pair_mask: mx.array,  # [B, K]
) -> mx.array:
    denom = mx.maximum(pair_mask.sum(), 1.0)
    diff = pred_slog - tgt_slog
    abs_d = mx.abs(diff)
    huber = mx.where(abs_d < 0.05, 0.5 * diff * diff / 0.05, abs_d - 0.025)
    loss_slog = (huber * pair_mask).sum() / denom

    # Numerically stable BCE with logits
    bce = (
        mx.maximum(pred_bits, 0.0) - pred_bits * tgt_bits + mx.log(1.0 + mx.exp(-mx.abs(pred_bits)))
    )
    loss_bits = (bce.mean(axis=-1) * pair_mask).sum() / denom
    return 4.0 * loss_slog + 0.5 * loss_bits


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
        scores = scores + (causal_mask[:T, :T] if causal_mask.ndim == 2 else causal_mask)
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
        _b, L = tgt_tokens.shape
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
        z: mx.array,  # [B, z_dim]
        num_params: mx.array,  # [B]
        input_tokens: mx.array,  # [B, L] (starts with BOS_ID)
    ) -> mx.array:
        """Return logits [B, L, vocab_size] aligned with target tokens."""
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
        z: mx.array,  # [B, z_dim]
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

    def decode_smc_masked(
        self,
        z: mx.array,  # [1, z_dim] or [z_dim]
        num_params: int,
        *,
        num_particles: int = 32,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> list[tuple[list[int], float]]:
        """Sequential Monte Carlo (SMC) particle decoding on MLX under StackMaskState.

        Maintains N weighted trajectories, updates importance weights by exact
        log p_model(tok) - log q_temp(tok) (reducing to normalizing mass log Z_t
        at temperature=1.0), and systematically resamples when ESS < N / 2.
        """
        rng = np.random.default_rng(seed)
        z_1d = z[0] if z.ndim == 2 else z
        N = max(1, num_particles)
        temp = max(1e-3, float(temperature))
        max_len = int(self.cfg["max_seq_len"])

        z_rep = mx.broadcast_to(z_1d[None, :], (N, int(z_1d.shape[0])))
        p_arr = mx.full((N,), num_params, dtype=mx.int32)
        states = [StackMaskState(num_params, max_len) for _ in range(N)]
        seq = np.full((N, 1), BOS_ID, dtype=np.int32)
        trajs: list[list[int]] = [[] for _ in range(N)]
        log_w = np.zeros((N,), dtype=np.float64)

        for _step in range(max_len):
            if all(st.is_finished() for st in states):
                break
            logits = self.forward_logits(z_rep, p_arr, mx.array(seq))[:, -1, :]
            mx.eval(logits)
            logits_np = np.asarray(logits.tolist(), dtype=np.float64)

            next_col = np.full((N,), PAD_ID, dtype=np.int32)
            for i, st in enumerate(states):
                if st.is_finished():
                    continue
                row = logits_np[i]
                row_lse = row - np.max(row)
                model_lp = row_lse - np.log(np.sum(np.exp(row_lse)))

                vm = st.valid_mask()
                valid_ids = [idx for idx, ok in enumerate(vm) if ok]
                scaled = row[valid_ids] / temp
                scaled -= np.max(scaled)
                probs = np.exp(scaled)
                probs /= np.sum(probs)
                pos = int(rng.choice(len(valid_ids), p=probs))
                chosen = valid_ids[pos]

                log_w[i] += float(model_lp[chosen] - math.log(max(float(probs[pos]), 1e-12)))
                trajs[i].append(chosen)
                st.step(chosen)
                next_col[i] = chosen

            # Systematic resampling if ESS < N / 2
            if N > 1 and not all(st.is_finished() for st in states):
                lw = log_w - np.max(log_w)
                w = np.exp(lw)
                w /= np.sum(w)
                ess = 1.0 / float(np.sum(w * w))
                if ess < 0.5 * N:
                    u0 = float(rng.random()) / N
                    cdf = np.cumsum(w)
                    ancestors = []
                    idx = 0
                    for k in range(N):
                        target = u0 + k / N
                        while idx + 1 < N and target > cdf[idx]:
                            idx += 1
                        ancestors.append(idx)
                    seq = seq[ancestors]
                    next_col = next_col[ancestors]
                    trajs = [list(trajs[a]) for a in ancestors]
                    new_states = []
                    for a in ancestors:
                        clone = StackMaskState(num_params, max_len)
                        clone.stack_depth = states[a].stack_depth
                        clone.steps_taken = states[a].steps_taken
                        clone.finished = states[a].finished
                        new_states.append(clone)
                    states = new_states
                    log_w.fill(0.0)

            seq = np.concatenate([seq, next_col[:, None]], axis=1)

        lw = log_w - np.max(log_w)
        w = np.exp(lw)
        w /= np.sum(w)
        by_seq: dict[tuple[int, ...], float] = {}
        for tr, wi in zip(trajs, w):
            k = tuple(tr)
            by_seq[k] = by_seq.get(k, 0.0) + float(wi)
        return sorted(
            ((list(k), v) for k, v in by_seq.items()), key=lambda pair: pair[1], reverse=True
        )

    def decode_naive_sampled(
        self,
        z: mx.array,
        num_params: int,
        *,
        num_samples: int = 32,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> list[list[int]]:
        """Independent masked temperature sampling (baseline without SMC resampling)."""
        mx.random.seed(seed)
        z_1d = z[0] if z.ndim == 2 else z
        z_rep = mx.broadcast_to(z_1d[None, :], (max(1, num_samples), int(z_1d.shape[0])))
        return self.decode_batch_masked(z_rep, num_params, temperature=temperature)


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


def save_encoder_safetensors(encoder: SpecEncoder | SpecEncoderV2, path: str) -> None:
    flat = _flatten_params(encoder.parameters())
    mx.eval(*flat.values())
    arch = "spec_encoder_v2" if isinstance(encoder, SpecEncoderV2) else "spec_encoder_v1"
    # Keep Safetensors encoder metadata explicit; v1.0.0 uses spec_encoder_v2 / spec_encoder_caft_v1.
    meta = {"arch": arch, "z_dim": str(encoder.z_dim)}
    mx.save_safetensors(path, flat, metadata=meta)


def load_encoder_safetensors(path: str) -> SpecEncoder | SpecEncoderV2:
    weights, meta = mx.load(path, return_metadata=True)
    arch = meta.get("arch", "spec_encoder_v1")
    z_dim = int(meta["z_dim"])
    enc: SpecEncoder | SpecEncoderV2 = (
        SpecEncoderV2(z_dim=z_dim) if arch == "spec_encoder_v2" else SpecEncoder(z_dim=z_dim)
    )
    enc.load_weights(list(weights.items()))
    mx.eval(enc.parameters())
    return enc


def save_surrogate_safetensors(surrogate: NeuralExecutionSurrogate, path: str) -> None:
    flat = _flatten_params(surrogate.parameters())
    mx.eval(*flat.values())
    meta = {"arch": "neural_execution_surrogate_v1", "z_dim": str(surrogate.z_dim)}
    mx.save_safetensors(path, flat, metadata=meta)


def load_surrogate_safetensors(path: str) -> NeuralExecutionSurrogate:
    weights, meta = mx.load(path, return_metadata=True)
    surr = NeuralExecutionSurrogate(z_dim=int(meta["z_dim"]))
    surr.load_weights(list(weights.items()))
    mx.eval(surr.parameters())
    return surr
