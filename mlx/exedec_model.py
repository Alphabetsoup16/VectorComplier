"""Neural ExeDec Execution-Trace Subgoal Policy in Apple Silicon MLX.

Predicts both:
1. Depth-0 subgoal / full programs (`initial_stack_depth = 0`) conditioned on I/O traces.
2. Depth-1 continuation suffixes (`initial_stack_depth = 1`) conditioned on an already-computed
   intermediate stack-top trace `s1` and target `y`, leveraging `target - s1` and `target ^ s1`
   trace features so composite programs compose cleanly as `[P1_body..., P_rest_body..., return]`.
"""
from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from model import TransformerBlock, _flatten_params, _scalar_features, gelu_tanh
from vocab import (
    BOS_ID,
    EMBEDDING_DIM,
    MAX_TOKEN_PARAMS,
    PAD_ID,
    RETURN_ID,
    STACK_EFFECTS,
    VOCAB_SIZE,
)

EXEDEC_MAX_SEQ_LEN = 24
EXEDEC_MAX_PAIRS = 16
TRACE_FEAT_DIM = 115


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def _exact_div(y: int, s: int) -> tuple[bool, int]:
    if s == 0:
        return (True, 0) if y == 0 else (False, 0)
    q, rem = divmod(abs(y), abs(s))
    if rem != 0:
        return False, 0
    return True, _i32(-q if (y < 0) ^ (s < 0) else q)


class ExeDecStackMaskState:
    """Finite-horizon Wasm stack automaton supporting ``initial_stack_depth`` 0 or 1."""

    def __init__(
        self,
        num_params: int,
        max_body_tokens: int,
        initial_stack_depth: int = 0,
    ) -> None:
        if not (0 <= num_params <= MAX_TOKEN_PARAMS):
            raise ValueError(f"num_params must be in 0..={MAX_TOKEN_PARAMS}, got {num_params}")
        if initial_stack_depth not in (0, 1):
            raise ValueError(f"initial_stack_depth must be 0 or 1, got {initial_stack_depth}")
        self.num_params = num_params
        self.max_body_tokens = max(2, max_body_tokens)
        self.stack_depth = initial_stack_depth
        self.steps_taken = 0
        self.finished = False

    def is_finished(self) -> bool:
        return self.finished

    def valid_mask(self) -> list[bool]:
        mask = [False] * VOCAB_SIZE
        if self.finished:
            return mask

        rem_non_return = max(0, (self.max_body_tokens - 1) - self.steps_taken)
        if self.stack_depth == 1:
            mask[RETURN_ID] = True
        if rem_non_return == 0:
            return mask

        rem_after = rem_non_return - 1
        for tok_id in range(3, VOCAB_SIZE):
            if 3 <= tok_id <= 6 and (tok_id - 3) >= self.num_params:
                continue
            pops, pushes = STACK_EFFECTS[tok_id]
            if self.stack_depth < pops:
                continue
            next_depth = self.stack_depth - pops + pushes
            reachable = (next_depth >= 1 and next_depth - 1 <= rem_after) or (
                next_depth == 0 and rem_after >= 1
            )
            mask[tok_id] = reachable
        return mask

    def step(self, tok_id: int) -> bool:
        mask = self.valid_mask()
        if not (0 <= tok_id < VOCAB_SIZE) or not mask[tok_id]:
            raise ValueError(
                f"token {tok_id} masked out (depth={self.stack_depth}, steps={self.steps_taken})"
            )
        if tok_id == RETURN_ID:
            self.steps_taken += 1
            self.finished = True
            return True
        pops, pushes = STACK_EFFECTS[tok_id]
        self.stack_depth = self.stack_depth - pops + pushes
        self.steps_taken += 1
        return False


def encode_trace_examples(
    num_params: int,
    inputs: list[list[int]],
    targets: list[int],
    s1_vals: list[int] | None = None,
    max_pairs: int = EXEDEC_MAX_PAIRS,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(x0..x3, s1, target, residual)` trace tuples into `(feats [K, 103], mask [K])`."""
    feats = np.zeros((max_pairs, TRACE_FEAT_DIM), dtype=np.float32)
    mask = np.zeros((max_pairs,), dtype=np.float32)
    has_s1 = 1.0 if s1_vals is not None else 0.0
    p_flags = [1.0 if num_params >= (k + 1) else 0.0 for k in range(4)]

    for idx, (args, y) in enumerate(zip(inputs[:max_pairs], targets[:max_pairs])):
        xs = [int(args[k]) if k < len(args) else 0 for k in range(4)]
        yi = _i32(int(y))
        if s1_vals is not None:
            si = _i32(int(s1_vals[idx]))
            diff_i = _i32(yi - si)
            xor_i = _i32(yi ^ si)
            div_ok, quot_i = _exact_div(yi, si)
            s_block = [
                *_scalar_features(si),
                *_scalar_features(diff_i),
                *_scalar_features(xor_i),
                float(div_ok),
                *(_scalar_features(quot_i) if div_ok else [0.0] * 11),
            ]
        else:
            si = 0
            s_block = [0.0] * 45

        rels = [
            has_s1,
            float(s1_vals is not None and yi == si),
            float(yi == xs[0]),
            float(yi == xs[1]),
            float(yi == xs[2]),
            float(s1_vals is not None and si == xs[0]),
            float(s1_vals is not None and si == xs[1]),
            float(xs[0] < xs[1]),
            float(xs[0] == xs[1]),
            float(xs[2] > 0),
            float(yi == 0),
        ]
        row = [
            *_scalar_features(xs[0]),
            *_scalar_features(xs[1]),
            *_scalar_features(xs[2]),
            *_scalar_features(xs[3]),
            *_scalar_features(yi),
            *s_block,
            *p_flags,
            *rels,
        ]
        feats[idx] = np.asarray(row, dtype=np.float32)
        mask[idx] = 1.0
    return feats, mask


class TraceStateEncoder(nn.Module):
    """DeepSets encoder over execution-trace state tuples `(inputs, s1, target)`."""

    def __init__(
        self,
        z_dim: int = EMBEDDING_DIM,
        hidden: int = 256,
        max_params: int = MAX_TOKEN_PARAMS,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.pair_fc1 = nn.Linear(TRACE_FEAT_DIM, 160)
        self.pair_fc2 = nn.Linear(160, hidden)
        self.pair_fc3 = nn.Linear(hidden, hidden)
        self.param_emb = nn.Embedding(max_params + 1, hidden)
        self.depth_emb = nn.Embedding(2, hidden)
        self.out_fc1 = nn.Linear(hidden * 4, hidden)
        self.out_ln1 = nn.LayerNorm(hidden, eps=1e-5)
        self.out_fc2 = nn.Linear(hidden, z_dim)
        self.out_ln2 = nn.LayerNorm(z_dim, eps=1e-5)

    def __call__(
        self,
        trace_feats: mx.array,   # [B, K, TRACE_FEAT_DIM]
        trace_mask: mx.array,    # [B, K]
        num_params: mx.array,    # [B]
        init_depth: mx.array,    # [B] in {0, 1}
    ) -> mx.array:
        h = gelu_tanh(self.pair_fc1(trace_feats))
        h = gelu_tanh(self.pair_fc2(h))
        h = self.pair_fc3(h)

        m = trace_mask[..., None]
        denom = mx.maximum(m.sum(axis=1), 1.0)
        mean_pool = (h * m).sum(axis=1) / denom

        very_neg = mx.full(h.shape, -1e9, dtype=h.dtype)
        max_pool = mx.where(m > 0.5, h, very_neg).max(axis=1)

        cat = mx.concatenate(
            [mean_pool, max_pool, self.param_emb(num_params), self.depth_emb(init_depth)],
            axis=-1,
        )
        z = self.out_ln1(gelu_tanh(self.out_fc1(cat)))
        return self.out_ln2(self.out_fc2(z))


class ExeDecPolicy(nn.Module):
    """Trace-conditioned masked causal Transformer for subgoal / continuation synthesis."""

    def __init__(
        self,
        z_dim: int = EMBEDDING_DIM,
        vocab_size: int = VOCAB_SIZE,
        max_seq_len: int = EXEDEC_MAX_SEQ_LEN,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 256,
        max_params: int = MAX_TOKEN_PARAMS,
    ) -> None:
        super().__init__()
        self.cfg = {
            "arch": "exedec_policy_v1",
            "z_dim": z_dim,
            "vocab_size": vocab_size,
            "max_seq_len": max_seq_len,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "max_params": max_params,
        }
        self.encoder = TraceStateEncoder(z_dim=z_dim, hidden=256, max_params=max_params)
        self.z_proj = nn.Linear(z_dim, d_model)
        self.param_emb = nn.Embedding(max_params + 1, d_model)
        self.depth_emb = nn.Embedding(2, d_model)
        self.z_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len + 1, d_model)
        self.blocks = [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def encode_state(
        self,
        trace_feats: mx.array,
        trace_mask: mx.array,
        num_params: mx.array,
        init_depth: mx.array,
    ) -> mx.array:
        return self.encoder(trace_feats, trace_mask, num_params, init_depth)

    def forward_from_z(
        self,
        z: mx.array,            # [B, z_dim]
        num_params: mx.array,   # [B]
        init_depth: mx.array,   # [B]
        input_tokens: mx.array, # [B, L]
    ) -> mx.array:
        z_tok = self.z_ln(
            self.z_proj(z) + self.param_emb(num_params) + self.depth_emb(init_depth)
        )[:, None, :]
        tok_e = self.tok_emb(input_tokens)
        seq = mx.concatenate([z_tok, tok_e], axis=1)
        T = seq.shape[1]
        x = seq + self.pos_emb(mx.arange(T))[None, :, :]
        mask = mx.triu(mx.full((T, T), -1e9, dtype=mx.float32), k=1)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.lm_head(self.ln_f(x)[:, 1:, :])

    def __call__(
        self,
        trace_feats: mx.array,
        trace_mask: mx.array,
        num_params: mx.array,
        init_depth: mx.array,
        input_tokens: mx.array,
    ) -> mx.array:
        z = self.encode_state(trace_feats, trace_mask, num_params, init_depth)
        return self.forward_from_z(z, num_params, init_depth, input_tokens)

    def propose_sequences(
        self,
        num_params: int,
        inputs: list[list[int]],
        targets: list[int],
        s1_vals: list[int] | None = None,
        *,
        num_samples: int = 16,
        temperature: float = 0.7,
        seed: int = 0,
    ) -> list[list[int]]:
        """Propose unique stack-valid token sequences `[greedy, sampled...]`."""
        init_depth = 1 if s1_vals is not None else 0
        feats_np, mask_np = encode_trace_examples(num_params, inputs, targets, s1_vals=s1_vals)
        z1 = self.encode_state(
            mx.array(feats_np[None, :, :]),
            mx.array(mask_np[None, :]),
            mx.array([num_params], dtype=mx.int32),
            mx.array([init_depth], dtype=mx.int32),
        )
        B = 1 + max(0, num_samples)
        z = mx.broadcast_to(z1, (B, int(z1.shape[1])))
        p_arr = mx.full((B,), num_params, dtype=mx.int32)
        d_arr = mx.full((B,), init_depth, dtype=mx.int32)

        max_len = int(self.cfg["max_seq_len"])
        states = [
            ExeDecStackMaskState(num_params, max_len, initial_stack_depth=init_depth)
            for _ in range(B)
        ]
        seq = mx.full((B, 1), BOS_ID, dtype=mx.int32)
        out_tokens: list[list[int]] = [[] for _ in range(B)]
        rng = np.random.default_rng(seed)

        for _ in range(max_len):
            if all(st.is_finished() for st in states):
                break
            logits = np.asarray(self.forward_from_z(z, p_arr, d_arr, seq)[:, -1, :])
            next_ids = np.full((B,), PAD_ID, dtype=np.int32)
            for b, st in enumerate(states):
                if st.is_finished():
                    continue
                vm = st.valid_mask()
                valid_ids = [idx for idx, ok in enumerate(vm) if ok]
                row = logits[b, valid_ids]
                if b == 0 or temperature <= 0.0:
                    chosen = valid_ids[int(np.argmax(row))]
                else:
                    scaled = (row - np.max(row)) / max(temperature, 1e-4)
                    probs = np.exp(scaled)
                    probs /= np.sum(probs)
                    chosen = valid_ids[int(rng.choice(len(valid_ids), p=probs))]
                next_ids[b] = chosen
                out_tokens[b].append(chosen)
                st.step(chosen)
            seq = mx.concatenate([seq, mx.array(next_ids[:, None])], axis=1)

        uniq: list[list[int]] = []
        seen: set[tuple[int, ...]] = set()
        for seq_out in out_tokens:
            k = tuple(seq_out)
            if seq_out and k not in seen:
                seen.add(k)
                uniq.append(seq_out)
        return uniq


def save_exedec_safetensors(model: ExeDecPolicy, path: str) -> None:
    flat = _flatten_params(model.parameters())
    mx.eval(*flat.values())
    meta = {k: str(v) for k, v in model.cfg.items()}
    mx.save_safetensors(path, flat, metadata=meta)


def load_exedec_safetensors(path: str) -> ExeDecPolicy:
    weights, meta = mx.load(path, return_metadata=True)
    model = ExeDecPolicy(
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
