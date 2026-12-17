#!/usr/bin/env python3
"""Train Frontier 1 joint CAFT part-whole encoder + prefix decoder (`spec_encoder_caft_v2` + `decoder_v6_caft`).

Uses multi-part I/O prefix conditioning (`s_sub` from `SpecEncoderCaftV1` projected via `part_proj`/`part_ln`
into positions `1..1+max_part_tokens` before `<bos>` and body tokens) so decoding attends directly over
individual I/O examples in addition to the whole latent vector `z in R^256`.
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
    MAX_SEQ_LEN,
    MAX_SPEC_PAIRS,
    TransformerBlock,
    _flatten_params,
    load_decoder_safetensors,
    load_encoder_safetensors,
)
from oracle_client import OracleClient, repo_root
from train_v3_rlvr import MAX_SEQ_LEN_V3, prepare_datasets
from vc_mlx import Z_DIM, SpecEncoderCaftV1, save_caft_encoder, save_safetensors
from vocab import BOS_ID, MAX_TOKEN_PARAMS, PAD_ID, VOCAB_SIZE, StackMaskState

MAX_PART_TOKENS = MAX_SPEC_PAIRS  # 16


class JointCaftDecoder(nn.Module):
    """Causal Transformer conditioned on `(z, num_params, s_sub[0..K])` matching Rust `SafetensorsLatentDecoder`."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        vocab_size: int = VOCAB_SIZE,
        max_seq_len: int = MAX_SEQ_LEN,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 256,
        max_params: int = MAX_TOKEN_PARAMS,
        max_part_tokens: int = MAX_PART_TOKENS,
    ) -> None:
        super().__init__()
        self.cfg: dict[str, Any] = {
            "arch": "latent_program_transformer_v1",
            "z_dim": z_dim,
            "vocab_size": vocab_size,
            "max_seq_len": max_seq_len,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "max_params": max_params,
            "max_part_tokens": max_part_tokens,
        }
        self.max_part_tokens = max_part_tokens
        self.z_proj = nn.Linear(z_dim, d_model)
        self.part_proj = nn.Linear(z_dim, d_model)
        self.part_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.param_emb = nn.Embedding(max_params + 1, d_model)
        self.z_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len + 1 + max_part_tokens, d_model)
        self.blocks = [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward_logits(
        self,
        z: mx.array,  # [B, z_dim]
        parts: mx.array,  # [B, P, z_dim] where P == max_part_tokens
        part_mask: mx.array,  # [B, P] float {0, 1}
        num_params: mx.array,  # [B]
        input_tokens: mx.array,  # [B, L]
    ) -> mx.array:
        b = z.shape[0]
        p_len = parts.shape[1]
        l_len = input_tokens.shape[1]

        z_tok = self.z_ln(self.z_proj(z) + self.param_emb(num_params))[:, None, :]
        p_tok = self.part_ln(self.part_proj(parts))
        t_tok = self.tok_emb(input_tokens)
        seq = mx.concatenate([z_tok, p_tok, t_tok], axis=1)  # [B, 1+P+L, D]

        total_t = 1 + p_len + l_len
        pos = self.pos_emb(mx.arange(total_t))[None, :, :]
        x = seq + pos

        causal = mx.triu(mx.full((total_t, total_t), -1e9, dtype=mx.float32), k=1)[None, None, :, :]
        col_active = mx.concatenate(
            [
                mx.ones((b, 1), dtype=mx.float32),
                part_mask.astype(mx.float32),
                mx.ones((b, l_len), dtype=mx.float32),
            ],
            axis=1,
        )
        key_pad = (1.0 - col_active)[:, None, None, :] * -1e9
        mask = causal + key_pad

        for blk in self.blocks:
            x = blk(x, mask)
        x = self.ln_f(x)
        return self.lm_head(x[:, 1 + p_len :, :])

    def decode_batch_masked(
        self,
        z: mx.array,
        parts: mx.array,
        part_mask: mx.array,
        num_params: int,
        *,
        temperature: float = 0.0,
    ) -> list[list[int]]:
        b = int(z.shape[0])
        max_len = int(self.cfg["max_seq_len"])
        p_arr = mx.full((b,), num_params, dtype=mx.int32)
        states = [StackMaskState(num_params, max_len) for _ in range(b)]
        seq = mx.full((b, 1), BOS_ID, dtype=mx.int32)
        out_tokens: list[list[int]] = [[] for _ in range(b)]

        for _step in range(max_len):
            logits = self.forward_logits(z, parts, part_mask, p_arr, seq)[:, -1, :]
            masks_np = np.zeros((b, VOCAB_SIZE), dtype=np.float32)
            for bi, st in enumerate(states):
                if st.is_finished():
                    masks_np[bi, :] = -1e9
                    masks_np[bi, PAD_ID] = 0.0
                else:
                    vm = st.valid_mask()
                    for k, ok in enumerate(vm):
                        masks_np[bi, k] = 0.0 if ok else -1e9
            masked = logits + mx.array(masks_np)
            next_ids = (
                mx.argmax(masked, axis=-1)
                if temperature <= 0.0
                else mx.random.categorical(masked / temperature)
            )
            mx.eval(next_ids)
            next_list = next_ids.tolist()
            all_done = True
            for bi, tid in enumerate(next_list):
                st = states[bi]
                if not st.is_finished():
                    out_tokens[bi].append(int(tid))
                    st.step(int(tid))
                if not st.is_finished():
                    all_done = False
            if all_done:
                break
            seq = mx.concatenate([seq, next_ids[:, None].astype(mx.int32)], axis=1)

        return out_tokens


class _JointTrainer(nn.Module):
    def __init__(self, enc: SpecEncoderCaftV1, dec: JointCaftDecoder) -> None:
        super().__init__()
        self.enc = enc
        self.dec = dec


def _save_decoder_v6_safetensors(dec: JointCaftDecoder, path: Path) -> None:
    flat = _flatten_params(dec.parameters())
    meta = {k: str(v) for k, v in dec.cfg.items()}
    save_safetensors(flat, path, metadata=meta, dtype="f32")


def _eval_rows_oracle(
    rows: list[dict[str, Any]],
    probes: dict[str, list[list[int]]],
    enc: Any,
    dec: Any,
    oracle: OracleClient,
    *,
    is_joint_caft: bool,
    smc_samples: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    greedy_hits = 0
    smc_hits = 0

    for np_val in (0, 1, 2):
        sub = [r for r in rows if int(r["num_params"]) == np_val]
        if not sub:
            continue
        feats = mx.array(np.stack([r["full_feats"] for r in sub], axis=0))
        masks = mx.array(np.stack([r["full_mask"] for r in sub], axis=0))
        nps = mx.array(np.full((len(sub),), np_val, dtype=np.int32))
        if is_joint_caft:
            z, parts = enc.forward_with_parts(feats, masks, nps)
            mx.eval(z, parts)
            greedy_toks = dec.decode_batch_masked(z, parts, masks, np_val, temperature=0.0)
        else:
            z = enc(feats, masks, nps)
            mx.eval(z)
            greedy_toks = dec.decode_batch_masked(z, np_val, temperature=0.0)

        p_inputs = probes[str(np_val)]
        g_req = [
            {
                "num_params": np_val,
                "tokens": greedy_toks[i],
                "cases": [
                    {"args": a, "expect_i32": int(y)} for a, y in zip(p_inputs, sub[i]["outputs"])
                ],
            }
            for i in range(len(sub))
        ]
        g_res = oracle.eval_tokens_batch(g_req)
        solved_idx: set[int] = set()
        for i, res in enumerate(g_res):
            if res.get("ok") and int(res.get("cases_passed", 0)) == int(res.get("cases_total", 1)):
                greedy_hits += 1
                solved_idx.add(i)

        # Evaluate best-of-K sampling for unresolved rows (approximating SMC beam budget)
        rem_indices = [i for i in range(len(sub)) if i not in solved_idx]
        if rem_indices and smc_samples > 0:
            mx.random.seed(seed + np_val)
            batch_z = z[mx.array(rem_indices)]
            cand_batches: list[list[list[int]]] = []
            for _ in range(smc_samples):
                if is_joint_caft:
                    b_parts = parts[mx.array(rem_indices)]
                    b_masks = masks[mx.array(rem_indices)]
                    cand_batches.append(
                        dec.decode_batch_masked(batch_z, b_parts, b_masks, np_val, temperature=0.9)
                    )
                else:
                    cand_batches.append(dec.decode_batch_masked(batch_z, np_val, temperature=0.9))
            check_req: list[dict[str, Any]] = []
            owner: list[int] = []
            for k_idx in range(smc_samples):
                for j, orig_i in enumerate(rem_indices):
                    check_req.append(
                        {
                            "num_params": np_val,
                            "tokens": cand_batches[k_idx][j],
                            "cases": [
                                {"args": a, "expect_i32": int(y)}
                                for a, y in zip(p_inputs, sub[orig_i]["outputs"])
                            ],
                        }
                    )
                    owner.append(orig_i)
            for s in range(0, len(check_req), 512):
                s_res = oracle.eval_tokens_batch(check_req[s : s + 512])
                for o_i, res in zip(owner[s : s + 512], s_res):
                    if res.get("ok") and int(res.get("cases_passed", 0)) == int(
                        res.get("cases_total", 1)
                    ):
                        solved_idx.add(o_i)
        smc_hits += len(solved_idx)

    n = max(len(rows), 1)
    return {
        "n": len(rows),
        "greedy_solved": greedy_hits,
        "greedy_rate": round(greedy_hits / n, 4),
        "smc_solved": smc_hits,
        "smc_rate": round(smc_hits / n, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    root = repo_root()
    enc_caft_v1_path = root / "models" / "spec_encoder_caft_v1.safetensors"
    enc_v3_path = root / "models" / "spec_encoder_v3.safetensors"
    dec_v3_path = root / "models" / "decoder_v3.safetensors"

    out_enc_path = root / "models" / "spec_encoder_caft_v2.safetensors"
    out_dec_path = root / "models" / "decoder_v6_caft.safetensors"
    parity_path = root / "benchmarks" / "fixtures" / "caft_v2_parity.json"
    results_path = root / "benchmarks" / "results" / "caft_v2_joint_results.json"

    t_start = time.perf_counter()
    probes, train_rows, _corpus_val, _ds_val, test_rows, _split_stats = prepare_datasets(
        root, seed=42, corpus_val_size=500
    )

    # Warm-start encoder from CAFT v1 and decoder from decoder_v3
    enc = SpecEncoderCaftV1()
    w_enc, _ = mx.load(str(enc_caft_v1_path), return_metadata=True)
    enc.load_weights([(k, v.astype(mx.float32)) for k, v in w_enc.items()])

    dec = JointCaftDecoder(max_seq_len=MAX_SEQ_LEN_V3, max_part_tokens=MAX_PART_TOKENS)
    w_dec, _ = mx.load(str(dec_v3_path), return_metadata=True)
    dec_flat = _flatten_params(dec.parameters())
    warm_dec: list[tuple[str, mx.array]] = []
    for k, v in w_dec.items():
        if k == "pos_emb.weight":
            # Keep pos 0 for z, initialize positions 1..17 near zero, map old 1..25 -> 17..41
            old_pe = np.asarray(v.astype(mx.float32).tolist(), dtype=np.float32)
            new_pe = np.zeros(
                (MAX_SEQ_LEN_V3 + 1 + MAX_PART_TOKENS, old_pe.shape[1]), dtype=np.float32
            )
            new_pe[0] = old_pe[0]
            new_pe[1 + MAX_PART_TOKENS :] = old_pe[1:]
            warm_dec.append((k, mx.array(new_pe)))
        elif k in dec_flat and tuple(v.shape) == tuple(dec_flat[k].shape):
            warm_dec.append((k, v.astype(mx.float32)))
    dec.load_weights(warm_dec, strict=False)
    mx.eval(enc.parameters(), dec.parameters())

    # Freeze reference z_v1 targets for mild latent anchor
    all_feats = np.stack([r["full_feats"] for r in train_rows], axis=0)
    all_masks = np.stack([r["full_mask"] for r in train_rows], axis=0)
    all_nps = np.asarray([int(r["num_params"]) for r in train_rows], dtype=np.int32)
    z_ref_chunks: list[np.ndarray] = []
    for s in range(0, len(train_rows), 256):
        zr = enc(
            mx.array(all_feats[s : s + 256]),
            mx.array(all_masks[s : s + 256]),
            mx.array(all_nps[s : s + 256]),
        )
        mx.eval(zr)
        z_ref_chunks.append(np.asarray(zr.tolist(), dtype=np.float32))
    all_z_ref = np.concatenate(z_ref_chunks, axis=0)

    n_train = len(train_rows)
    inp_arr = np.full((n_train, MAX_SEQ_LEN_V3), PAD_ID, dtype=np.int32)
    tgt_arr = np.full((n_train, MAX_SEQ_LEN_V3), PAD_ID, dtype=np.int32)
    for i, r in enumerate(train_rows):
        toks = r["tokens"][:MAX_SEQ_LEN_V3]
        inp_seq = [BOS_ID, *toks[:-1]]
        inp_arr[i, : len(inp_seq)] = inp_seq
        tgt_arr[i, : len(toks)] = toks

    trainer = _JointTrainer(enc, dec)
    opt = optim.AdamW(learning_rate=2.2e-4, weight_decay=1e-4)

    def loss_fn(
        m: _JointTrainer,
        fb: mx.array,
        mb: mx.array,
        npb: mx.array,
        in_tok: mx.array,
        tg_tok: mx.array,
        z_anchor: mx.array,
    ) -> mx.array:
        z_w, s_sub = m.enc.forward_with_parts(fb, mb, npb)
        logits = m.dec.forward_logits(z_w, s_sub, mb, npb, in_tok)
        ce_all = nn.losses.cross_entropy(logits, tg_tok, reduction="none")
        tok_mask = (tg_tok != PAD_ID).astype(mx.float32)
        loss_ce = mx.sum(ce_all * tok_mask) / mx.maximum(mx.sum(tok_mask), 1.0)
        loss_anc = mx.mean((z_w - z_anchor) ** 2)
        return loss_ce + 0.05 * loss_anc

    loss_and_grad = nn.value_and_grad(trainer, loss_fn)
    rng = np.random.default_rng(909)
    bs = 64
    epochs = 14
    final_loss = 0.0
    for ep in range(epochs):
        perm = rng.permutation(n_train)
        ep_losses: list[float] = []
        for s in range(0, n_train, bs):
            idx = perm[s : s + bs]
            if len(idx) < 8:
                continue
            loss_val, grads = loss_and_grad(
                trainer,
                mx.array(all_feats[idx]),
                mx.array(all_masks[idx]),
                mx.array(all_nps[idx]),
                mx.array(inp_arr[idx]),
                mx.array(tgt_arr[idx]),
                mx.array(all_z_ref[idx]),
            )
            opt.update(trainer, grads)
            mx.eval(trainer.parameters(), opt.state, loss_val)
            ep_losses.append(float(loss_val.item()))
        final_loss = float(np.mean(ep_losses))
        print(f"epoch {ep + 1:2d}/{epochs}: loss={final_loss:.4f}")
        if not np.isfinite(final_loss):
            raise RuntimeError(f"NaN/Inf detected at epoch {ep + 1}")

    save_caft_encoder(enc, out_enc_path, dtype="f32")
    _save_decoder_v6_safetensors(dec, out_dec_path)

    # Evaluate first 500 test rows strictly against baseline (spec_encoder_v3 + decoder_v3)
    eval_rng = random.Random(42)
    eval_rows = eval_rng.sample(test_rows, min(500, len(test_rows)))
    enc_v3 = load_encoder_safetensors(str(enc_v3_path))
    dec_v3 = load_decoder_safetensors(str(dec_v3_path))

    with OracleClient(root) as oracle:
        base_metrics = _eval_rows_oracle(
            eval_rows, probes, enc_v3, dec_v3, oracle, is_joint_caft=False
        )
        joint_metrics = _eval_rows_oracle(eval_rows, probes, enc, dec, oracle, is_joint_caft=True)

    promoted = bool(
        joint_metrics["greedy_rate"] > base_metrics["greedy_rate"]
        and joint_metrics["smc_rate"] >= base_metrics["smc_rate"]
    )
    print("Baseline v0.8.0:", base_metrics)
    print("Joint CAFT v2:", joint_metrics, "promoted=", promoted)

    # Compute exact IEEE-754 parity fixtures on mx.cpu (Metal fast-math diverges up to ~3e-3 on tanh)
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        from model import encode_spec_pairs

        parity_specs = [
            {"num_params": 2, "cases": [([1, 2], 3), ([40, 2], 42), ([-5, 5], 0), ([7, -3], 4)]},
            {"num_params": 2, "cases": [([5, 2], 3), ([10, 4], 6), ([1, 1], 0), ([-2, 3], -5)]},
            {"num_params": 1, "cases": [([0], 1), ([1], 2), ([41], 42), ([-3], -2)]},
        ]
        parity_items: list[dict[str, Any]] = []
        for sp in parity_specs:
            np_val = int(sp["num_params"])
            cases = [(list(a), int(y)) for a, y in sp["cases"]]
            f_np, m_np = encode_spec_pairs(np_val, cases)
            fb = mx.array(f_np[None, :, :])
            mb = mx.array(m_np[None, :])
            npb = mx.array([np_val], dtype=mx.int32)
            z_cpu, parts_cpu = enc.forward_with_parts(fb, mb, npb)
            toks = dec.decode_batch_masked(z_cpu, parts_cpu, mb, np_val, temperature=0.0)[0]
            step0_logits = dec.forward_logits(
                z_cpu, parts_cpu, mb, npb, mx.full((1, 1), BOS_ID, dtype=mx.int32)
            )[0, 0]
            mx.eval(z_cpu, parts_cpu, step0_logits)
            parity_items.append(
                {
                    "num_params": np_val,
                    "cases": [{"args": a, "expect_i32": y} for a, y in cases],
                    "mlx_z": [round(float(x), 7) for x in z_cpu[0].tolist()],
                    "mlx_parts_count": len(cases),
                    "mlx_tokens": toks,
                    "mlx_step0_logits": [round(float(x), 7) for x in step0_logits.tolist()],
                }
            )
    finally:
        mx.set_default_device(prev_dev)

    parity_path.parent.mkdir(parents=True, exist_ok=True)
    parity_path.write_text(
        json.dumps({"schema_version": 1, "cases": parity_items}, indent=2) + "\n",
        encoding="utf-8",
    )

    results = {
        "schema_version": 1,
        "train_examples": n_train,
        "eval_examples": len(eval_rows),
        "epochs": epochs,
        "final_train_loss": round(final_loss, 4),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "baseline_v080_default": base_metrics,
        "joint_caft_v2": joint_metrics,
        "promoted_to_default": promoted,
        "models": {
            "spec_encoder": "models/spec_encoder_caft_v2.safetensors",
            "decoder": "models/decoder_v6_caft.safetensors",
        },
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
