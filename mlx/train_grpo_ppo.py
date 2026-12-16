#!/usr/bin/env python3
"""Stabilized PPO-Clipped GRPO Fine-Tuning with Frozen SpecEncoderV2 & Validation Gate.

Fixes the Phase-2 unclipped REINFORCE stability drop (`0.6259 -> 0.3675`) by:
1. Freezing `SpecEncoderV2` (`models/spec_encoder_v1.safetensors`) so the semantic embedding manifold
   never drifts during RL fine-tuning.
2. Keeping a frozen Stage-1 snapshot `ref_decoder` (`models/decoder_v1.safetensors`) to compute
   token-level reference log-probabilities `ref_logp`.
3. Sampling constraint-masked rollouts (G=4) under `old_decoder`, computing group-relative advantages
   with variance filtering, and updating ONLY `decoder` with PPO clipped ratio `[0.8, 1.2]`, K3 KL
   regularization (`kl_beta=0.05`), low learning rate (`lr=5e-5`), and L2 grad clipping (`0.5`).
4. Evaluating both baseline & post-PPO validation accuracy (`split=="val"`) and only saving/promoting
   updated `decoder` weights if validation strictly holds or improves (`post_val >= pre_val`).
"""

from __future__ import annotations

import json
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
    encode_spec_pairs,
    load_decoder_safetensors,
    load_encoder_safetensors,
    save_decoder_safetensors,
)
from oracle_client import OracleClient, repo_root
from vocab import BOS_ID, PAD_ID, VOCAB_SIZE, StackMaskState


def evaluate_split_greedy(
    decoder, encoder, raw: dict, split_name: str, oracle: OracleClient
) -> dict[str, Any]:
    probe_inputs = raw["probe_inputs"]
    rows = [r for r in raw["rows"] if r["split"] == split_name]
    exact = 0
    valid = 0
    rates: list[float] = []
    batch_size = 64
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        feats = np.zeros((len(chunk), MAX_SPEC_PAIRS, 41), dtype=np.float32)
        masks = np.zeros((len(chunk), MAX_SPEC_PAIRS), dtype=np.float32)
        nps = np.zeros((len(chunk),), dtype=np.int32)
        for i, r in enumerate(chunk):
            np_ = int(r["num_params"])
            nps[i] = np_
            pairs = list(zip(probe_inputs[str(np_)], r["outputs"]))
            f, m = encode_spec_pairs(np_, pairs, MAX_SPEC_PAIRS)
            feats[i] = f
            masks[i] = m
        z_arr = encoder(mx.array(feats), mx.array(masks), mx.array(nps))
        mx.eval(z_arr)
        eval_items = []
        for i, r in enumerate(chunk):
            np_ = int(r["num_params"])
            toks = decoder.decode_batch_masked(z_arr[i : i + 1], np_, temperature=0.0)[0]
            cases = [
                {"args": a, "expect_i32": int(y)}
                for a, y in zip(probe_inputs[str(np_)], r["outputs"])
            ]
            eval_items.append({"num_params": np_, "tokens": toks, "cases": cases})
        for res in oracle.eval_tokens_batch(eval_items):
            if res["validate_ok"]:
                valid += 1
            ex = float(res["execute_rate"])
            rates.append(ex)
            if ex >= 1.0:
                exact += 1
    n = len(rows)
    return {
        "split": split_name,
        "programs": n,
        "validate_rate": round(valid / max(1, n), 4),
        "avg_execute_rate": round(sum(rates) / max(1, n), 4),
        "exact_programs": exact,
        "exact_match_rate": round(exact / max(1, n), 4),
    }


def _clip_grad_norm(grads: Any, max_norm: float = 0.5) -> Any:
    """Global L2 gradient clipping over nested MLX parameter trees."""
    sq_sum = 0.0

    def _accum(g: Any) -> Any:
        nonlocal sq_sum
        if isinstance(g, dict):
            return {k: _accum(v) for k, v in g.items()}
        if isinstance(g, list):
            return [_accum(v) for v in g]
        if isinstance(g, mx.array):
            sq_sum += float(mx.sum(g * g).item())
        return g

    _accum(grads)
    norm = float(np.sqrt(sq_sum))
    if norm <= max_norm or norm == 0.0:
        return grads
    scale = max_norm / (norm + 1e-8)

    def _scale(g: Any) -> Any:
        if isinstance(g, dict):
            return {k: _scale(v) for k, v in g.items()}
        if isinstance(g, list):
            return [_scale(v) for v in g]
        if isinstance(g, mx.array):
            return g * scale
        return g

    return _scale(grads)


def _compute_masked_token_logprobs(
    decoder,
    z: mx.array,  # [N, z_dim]
    num_params: mx.array,  # [N]
    inp_tokens: mx.array,  # [N, L]
    tgt_tokens: mx.array,  # [N, L]
    valid_mask: mx.array,  # [N, L] float (1.0 on real tokens, 0.0 on PAD)
    grammar_masks: mx.array,  # [N, L, VOCAB_SIZE] float (0.0 allowed, -1e9 forbidden)
) -> mx.array:
    """Compute per-token log-probability log pi(a_t | s_t) under grammar constraints."""
    logits = decoder.forward_logits(z, num_params, inp_tokens) + grammar_masks
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    selected = mx.take_along_axis(log_probs, tgt_tokens[:, :, None], axis=-1)[:, :, 0]
    return selected * valid_mask


def _build_rollout_tensors(
    seqs: list[list[int]], num_params: int
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Build [N, L] inputs, targets, valid_mask, and [N, L, VOCAB_SIZE] exact grammar masks."""
    n = len(seqs)
    max_l = max(len(s) for s in seqs)
    inp = np.full((n, max_l), PAD_ID, dtype=np.int32)
    tgt = np.full((n, max_l), PAD_ID, dtype=np.int32)
    vmask = np.zeros((n, max_l), dtype=np.float32)
    gmask = np.zeros((n, max_l, VOCAB_SIZE), dtype=np.float32)

    for b, seq in enumerate(seqs):
        st = StackMaskState(num_params, MAX_SEQ_LEN)
        for t_idx, tok in enumerate(seq):
            inp[b, t_idx] = BOS_ID if t_idx == 0 else seq[t_idx - 1]
            tgt[b, t_idx] = tok
            vmask[b, t_idx] = 1.0
            row_mask = st.valid_mask()
            for v in range(VOCAB_SIZE):
                gmask[b, t_idx, v] = 0.0 if row_mask[v] else -1e9
            if not st.is_finished():
                st.step(tok)

    return mx.array(inp), mx.array(tgt), mx.array(vmask), mx.array(gmask)


def run_ppo_grpo(
    dataset_path: Path | None = None,
    *,
    num_iters: int = 20,
    tasks_per_iter: int = 8,
    group_size: int = 4,
    ppo_epochs: int = 1,
    lr: float = 1.5e-5,
    clip_eps: float = 0.1,
    kl_beta: float = 0.35,
    sft_anchor: float = 0.25,
    seed: int = 2026,
    promote_weights: bool = True,
) -> dict[str, Any]:
    root = repo_root()
    ds_path = dataset_path or (root / "mlx" / "data" / "dataset_v2.json")
    raw = json.loads(ds_path.read_text(encoding="utf-8"))
    probe_inputs = raw["probe_inputs"]
    train_rows = [r for r in raw["rows"] if r["split"] == "train"]
    _val_rows = [r for r in raw["rows"] if r["split"] == "val"]

    decoder_path = root / "models" / "decoder_v1.safetensors"
    encoder_path = root / "models" / "spec_encoder_v1.safetensors"

    # Load frozen SpecEncoderV2 and Stage-1 reference Decoder
    encoder = load_encoder_safetensors(str(encoder_path))
    encoder.freeze()
    ref_decoder = load_decoder_safetensors(str(decoder_path))
    ref_decoder.freeze()
    decoder = load_decoder_safetensors(str(decoder_path))

    # Prepare train prompt groups partitioned by arity via frozen SpecEncoderV2
    train_by_arity: dict[int, list[tuple[dict, list[dict]]]] = {p: [] for p in range(5)}
    batch_size = 64
    for start in range(0, len(train_rows), batch_size):
        chunk = train_rows[start : start + batch_size]
        feats = np.zeros((len(chunk), MAX_SPEC_PAIRS, 41), dtype=np.float32)
        masks = np.zeros((len(chunk), MAX_SPEC_PAIRS), dtype=np.float32)
        nps = np.zeros((len(chunk),), dtype=np.int32)
        cases_list: list[list[dict[str, Any]]] = []
        for i, row in enumerate(chunk):
            np_ = int(row["num_params"])
            nps[i] = np_
            pairs = list(zip(probe_inputs[str(np_)], row["outputs"]))
            f, m = encode_spec_pairs(np_, pairs, MAX_SPEC_PAIRS)
            feats[i] = f
            masks[i] = m
            cases_list.append([{"args": a, "expect_i32": int(y)} for a, y in pairs])
        z_batch = encoder(mx.array(feats), mx.array(masks), mx.array(nps))
        mx.eval(z_batch)
        for i, row in enumerate(chunk):
            np_ = int(row["num_params"])
            train_by_arity[np_].append(({"row": row, "z": z_batch[i]}, cases_list[i]))

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    with OracleClient() as oracle:
        pre_val = evaluate_split_greedy(decoder, encoder, raw, "val", oracle)
        pre_test = evaluate_split_greedy(decoder, encoder, raw, "test", oracle)

        optimizer = optim.AdamW(learning_rate=lr, weight_decay=1e-4)

        def ppo_loss_fn(
            dec,
            z_arr,
            np_arr,
            inp,
            tgt,
            vmask,
            gmask,
            old_lp,
            ref_lp,
            adv_arr,
            sft_z,
            sft_np,
            sft_inp,
            sft_tgt,
            sft_vmask,
            sft_gmask,
        ):
            new_lp = _compute_masked_token_logprobs(dec, z_arr, np_arr, inp, tgt, vmask, gmask)
            log_ratio = mx.clip(new_lp - old_lp, -5.0, 5.0)
            ratio = mx.exp(log_ratio)
            clipped_ratio = mx.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            adv_2d = adv_arr[:, None]
            surr1 = ratio * adv_2d
            surr2 = clipped_ratio * adv_2d
            policy_loss = -mx.sum(mx.minimum(surr1, surr2) * vmask) / mx.maximum(mx.sum(vmask), 1.0)
            # Unbiased positive K3 KL penalty vs frozen Stage-1 ref_decoder
            log_r_ref = mx.clip(ref_lp - new_lp, -6.0, 6.0)
            kl_tok = mx.exp(log_r_ref) - log_r_ref - 1.0
            kl_loss = mx.sum(kl_tok * vmask) / mx.maximum(mx.sum(vmask), 1.0)
            # Ground-truth supervised CE anchor preserves greedy mode while PPO improves sampling
            sft_lp = _compute_masked_token_logprobs(
                dec, sft_z, sft_np, sft_inp, sft_tgt, sft_vmask, sft_gmask
            )
            sft_ce = -mx.sum(sft_lp) / mx.maximum(mx.sum(sft_vmask), 1.0)
            return policy_loss + kl_beta * kl_loss + sft_anchor * sft_ce, (policy_loss, kl_loss)

        loss_and_grad = nn.value_and_grad(decoder, ppo_loss_fn)

        history: list[dict[str, float]] = []
        valid_arities = [p for p, items in train_by_arity.items() if len(items) >= tasks_per_iter]
        updates_applied = 0

        for step in range(num_iters):
            np_ = int(valid_arities[step % len(valid_arities)])
            pool = train_by_arity[np_]
            chosen_idx = rng.choice(len(pool), size=min(tasks_per_iter, len(pool)), replace=False)

            all_seqs: list[list[int]] = []
            all_z: list[mx.array] = []
            all_adv: list[float] = []
            batch_rewards: list[float] = []
            sft_seqs: list[list[int]] = []
            sft_z_list: list[mx.array] = []

            for ci in chosen_idx:
                info, cases = pool[int(ci)]
                z_vec = info["z"]
                sft_seqs.append([int(t) for t in info["row"]["tokens"]])
                sft_z_list.append(z_vec)
                z_rep = mx.repeat(z_vec[None, :], group_size, axis=0)
                seqs = decoder.decode_batch_masked(z_rep, np_, temperature=0.6)
                eval_items = [{"num_params": np_, "tokens": s, "cases": cases} for s in seqs]
                eval_res = oracle.eval_tokens_batch(eval_items)
                rewards = np.array(
                    [
                        float(r["execute_rate"])
                        + (0.5 if float(r["execute_rate"]) >= 1.0 else 0.0)
                        - 0.005 * len(s)
                        for r, s in zip(eval_res, seqs)
                    ],
                    dtype=np.float32,
                )
                batch_rewards.extend(rewards.tolist())
                std = float(np.std(rewards))
                if std < 1e-4:
                    continue
                adv = (rewards - float(np.mean(rewards))) / (std + 1e-6)
                for s, a in zip(seqs, adv.tolist()):
                    all_seqs.append(s)
                    all_z.append(z_vec)
                    all_adv.append(float(np.clip(a, -3.0, 3.0)))

            if not all_seqs:
                continue

            z_arr = mx.stack(all_z, axis=0)
            np_arr = mx.full((len(all_seqs),), np_, dtype=mx.int32)
            inp, tgt, vmask, gmask = _build_rollout_tensors(all_seqs, np_)
            adv_arr = mx.array(np.array(all_adv, dtype=np.float32))

            old_lp = mx.stop_gradient(
                _compute_masked_token_logprobs(decoder, z_arr, np_arr, inp, tgt, vmask, gmask)
            )
            ref_lp = mx.stop_gradient(
                _compute_masked_token_logprobs(ref_decoder, z_arr, np_arr, inp, tgt, vmask, gmask)
            )
            mx.eval(old_lp, ref_lp)

            sft_z = mx.stack(sft_z_list, axis=0)
            sft_np = mx.full((len(sft_seqs),), np_, dtype=mx.int32)
            sft_inp, sft_tgt, sft_vmask, sft_gmask = _build_rollout_tensors(sft_seqs, np_)

            last_loss = 0.0
            last_kl = 0.0
            for _ in range(ppo_epochs):
                (loss_val, (_ploss, kl_val)), grads = loss_and_grad(
                    decoder,
                    z_arr,
                    np_arr,
                    inp,
                    tgt,
                    vmask,
                    gmask,
                    old_lp,
                    ref_lp,
                    adv_arr,
                    sft_z,
                    sft_np,
                    sft_inp,
                    sft_tgt,
                    sft_vmask,
                    sft_gmask,
                )
                grads = _clip_grad_norm(grads, max_norm=0.5)
                optimizer.update(decoder, grads)
                mx.eval(decoder.parameters(), optimizer.state, loss_val, kl_val)
                last_loss = float(loss_val.item())
                last_kl = float(kl_val.item())
                updates_applied += 1

            history.append(
                {
                    "iter": float(step),
                    "mean_reward": round(float(np.mean(batch_rewards)), 4),
                    "loss": round(last_loss, 5),
                    "kl": round(last_kl, 5),
                    "rollouts": float(len(all_seqs)),
                }
            )

        post_val = evaluate_split_greedy(decoder, encoder, raw, "val", oracle)
        post_test = evaluate_split_greedy(decoder, encoder, raw, "test", oracle)

    promoted = False
    if promote_weights and (
        post_val["exact_match_rate"] >= pre_val["exact_match_rate"]
        and post_val["avg_execute_rate"] >= pre_val["avg_execute_rate"] - 1e-4
    ):
        save_decoder_safetensors(decoder, str(decoder_path))
        promoted = True

    return {
        "encoder_frozen": True,
        "ppo_clip_range": [1.0 - clip_eps, 1.0 + clip_eps],
        "kl_beta": kl_beta,
        "lr": lr,
        "grad_clip_norm": 0.5,
        "updates_applied": updates_applied,
        "pre_val": pre_val,
        "post_val": post_val,
        "pre_test": pre_test,
        "post_test": post_test,
        "promoted": promoted,
        "history_tail": history[-5:],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    rep = run_ppo_grpo()
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
