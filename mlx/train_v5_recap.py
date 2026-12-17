#!/usr/bin/env python3
"""Train `v5` online RECAP neural compiler checkpoints on Apple Silicon MLX:

1. `models/value_expert_v2.safetensors` — 5-bin distributional critic trained on balanced online
   CEGIS + Flow rollouts spanning failed (bin 0), partial (bin 1), spec-gaming (bin 2),
   Z3-verbose / bloated (bin 3), and Z3-minimal (bin 4) programs.
2. `models/latent_flow_v2.safetensors` — Conditional Rectified Flow trained over Z3-verified basins
   harvested from online `decoder_v3` + `latent_flow_v1` + local latent exploration.
3. `models/decoder_v5.safetensors` — Advantage-conditioned `decoder_v3` fine-tune (`adv_embed`)
   with KL anchoring to `decoder_v3` and balanced positive/negative contrast pairs.

Evaluates strictly side-by-side against `v0.7.0` (`decoder_v3`, `value_expert_v1`, `latent_flow_v1`)
on the 500-task held-out `dataset_v2` test split with formal Z3 verification and writes
`benchmarks/results/recap_v5_results.json`.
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
    LatentProgramTransformer,
    SpecEncoderV2,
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
    _save_decoder_v4_safetensors,
    _save_flow_safetensors,
    _save_value_safetensors,
    _spearman_corr,
    _time_sin_cos_np,
)
from vocab import BOS_ID, NAME_TO_ID, PAD_ID


def _load_value_safetensors(path: Path) -> ValueExpertV1:
    w, meta = mx.load(str(path), return_metadata=True)
    hidden = int(meta.get("hidden_dim", "256"))
    critic = ValueExpertV1(z_dim=Z_DIM, hidden_dim=hidden, num_bins=VALUE_BINS)
    critic.load_weights(list(w.items()))
    mx.eval(critic.parameters())
    return critic


def _load_flow_safetensors(path: Path) -> LatentFlowV1:
    w, meta = mx.load(str(path), return_metadata=True)
    hidden = int(meta.get("hidden_dim", "384"))
    steps = int(meta.get("n_steps", "8"))
    flow = LatentFlowV1(z_dim=Z_DIM, t_dim=16, hidden_dim=hidden, n_steps=steps)
    flow.load_weights(list(w.items()))
    mx.eval(flow.parameters())
    return flow


ADD_ID = NAME_TO_ID["i32_add"]
XOR_ID = NAME_TO_ID["i32_xor"]
CONST0_ID = NAME_TO_ID["i32_const_0"]
RET_ID = NAME_TO_ID["return"]


def _make_verbose_z3_bloat(toks: list[int]) -> list[int] | None:
    """Create a strictly longer Z3-equivalent program (`... + 0` or `... ^ 0`) for bin-3 supervision."""
    if not toks or toks[-1] != RET_ID or len(toks) + 2 > MAX_SEQ_LEN_V3:
        return None
    op = ADD_ID if (len(toks) % 2 == 0) else XOR_ID
    bloated = [*toks[:-1], CONST0_ID, op, RET_ID]
    return bloated


def _encode_all(encoder: SpecEncoderV2, rows: list[dict[str, Any]], bs: int = 128) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for s in range(0, len(rows), bs):
        ch = rows[s : s + bs]
        feats = mx.array(np.stack([r["full_feats"] for r in ch], axis=0))
        masks = mx.array(np.stack([r["full_mask"] for r in ch], axis=0))
        nps = mx.array(np.asarray([r["num_params"] for r in ch], dtype=np.int32))
        zc = encoder(feats, masks, nps)
        mx.eval(zc)
        chunks.append(np.asarray(zc.tolist(), dtype=np.float32))
    return np.concatenate(chunks, axis=0)


def _collect_recap_trajectories(
    train_rows: list[dict[str, Any]],
    probes: dict[str, list[list[int]]],
    encoder: SpecEncoderV2,
    decoder_v3: LatentProgramTransformer,
    flow_v1: LatentFlowV1,
    oracle: OracleClient,
    z3: BatchZ3Verifier,
    *,
    num_specs: int = 2_800,
    seed: int = 2026,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Generate online RECAP trajectories with dense coverage of bins 0..4."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    chosen = rng.sample(train_rows, min(num_specs, len(train_rows)))
    z_cond_all = _encode_all(encoder, chosen)

    # Batch sample 4 flow_v1 latent proposals per spec.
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
        v = flow_v1(z_mx, zc_mx, t_emb)
        z_mx = z_mx + dt * v
    mx.eval(z_mx)
    flow_props = np.asarray(z_mx.tolist(), dtype=np.float32).reshape(n_chosen, flow_k, Z_DIM)

    samples_z: list[np.ndarray] = []
    samples_zc: list[np.ndarray] = []
    samples_row: list[dict[str, Any]] = []
    decode_items: list[tuple[np.ndarray, int]] = []

    for i, r in enumerate(chosen):
        zc = z_cond_all[i]
        # Clean, noisy exploration, 2 online Flow_v1 proposals, and mismatched cross-spec negative
        cand_zs = [
            zc,
            zc + np_rng.normal(0.0, 0.25, size=(Z_DIM,)).astype(np.float32),
            zc + np_rng.normal(0.0, 0.65, size=(Z_DIM,)).astype(np.float32),
            flow_props[i, 0],
            flow_props[i, 1],
            z_cond_all[(i + 97) % n_chosen],
        ]
        for cz in cand_zs:
            samples_z.append(cz)
            samples_zc.append(zc)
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

    eval_payload = []
    for k, r in enumerate(samples_row):
        np_ = int(r["num_params"])
        cases = [{"args": a, "expect_i32": int(y)} for a, y in zip(probes[str(np_)], r["outputs"])]
        eval_payload.append({"num_params": np_, "tokens": decoded_toks[k], "cases": cases})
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
        verdicts = z3.verify_pairs([(np_, c, t) for _, np_, c, t in z3_queries])
        for (k, _, _, _), ok in zip(z3_queries, verdicts):
            if ok:
                z3_ok.add(k)

    all_z: list[np.ndarray] = list(samples_z)
    all_zc: list[np.ndarray] = list(samples_zc)
    all_bins: list[int] = []
    all_toks: list[list[int]] = list(decoded_toks)
    all_nps: list[int] = [int(r["num_params"]) for r in samples_row]

    for k, r in enumerate(samples_row):
        rate = float(rates[k])
        if k in z3_ok:
            b = 4 if len(decoded_toks[k]) <= len(r["tokens"]) else 3
        elif rate >= 1.0:
            b = 2  # spec-gaming!
        elif rate >= 0.45:
            b = 1
        else:
            b = 0
        all_bins.append(b)

    # Inject synthetic algebraic bin-3 (Z3-proven non-minimal bloat) + bin-4 canonical anchors
    for i, r in enumerate(chosen):
        zc = z_cond_all[i]
        all_z.append(zc)
        all_zc.append(zc)
        all_bins.append(4)
        all_toks.append(r["tokens"])
        all_nps.append(int(r["num_params"]))

        bloated = _make_verbose_z3_bloat(r["tokens"])
        if bloated is not None and (i % 3 == 0):
            all_z.append(zc + np_rng.normal(0.0, 0.12, size=(Z_DIM,)).astype(np.float32))
            all_zc.append(zc)
            all_bins.append(3)
            all_toks.append(bloated)
            all_nps.append(int(r["num_params"]))

    valid_idxs = [
        k for k, (t, n) in enumerate(zip(all_toks, all_nps)) if passes_stack_mask_v24(t, n)
    ]
    n_tot = len(valid_idxs)
    inps = np.full((n_tot, MAX_SEQ_LEN_V3), PAD_ID, dtype=np.int32)
    tgts = np.full((n_tot, MAX_SEQ_LEN_V3), PAD_ID, dtype=np.int32)
    for out_i, k in enumerate(valid_idxs):
        toks = all_toks[k]
        seq_len = len(toks)
        inps[out_i, :seq_len] = [BOS_ID, *toks[:-1]]
        tgts[out_i, :seq_len] = toks

    traj = {
        "z": np.stack([all_z[k] for k in valid_idxs], axis=0),
        "z_cond": np.stack([all_zc[k] for k in valid_idxs], axis=0),
        "bins": np.asarray([all_bins[k] for k in valid_idxs], dtype=np.int32),
        "num_params": np.asarray([all_nps[k] for k in valid_idxs], dtype=np.int32),
        "inp": inps,
        "tgt": tgts,
    }
    return traj, z_cond_all


def _train_value_expert_v2(
    traj: dict[str, np.ndarray], out_path: Path, seed: int = 101
) -> tuple[ValueExpertV1, dict[str, Any]]:
    mx.random.seed(seed)
    np_rng = np.random.default_rng(seed)
    n_tot = len(traj["bins"])
    perm = np_rng.permutation(n_tot)
    n_val = max(600, int(0.12 * n_tot))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    # Inverse-frequency sample weights clamped to [0.5, 4.0] so sparse middle bins (1, 2, 3) count!
    counts = np.bincount(traj["bins"][tr_idx], minlength=VALUE_BINS).astype(np.float32)
    inv_w = np.clip((counts.mean() / np.maximum(counts, 1.0)), 0.5, 4.0).astype(np.float32)

    critic = ValueExpertV1(z_dim=Z_DIM, hidden_dim=384, num_bins=VALUE_BINS)
    opt = optim.AdamW(learning_rate=2.5e-4, weight_decay=1e-4)
    w_mx = mx.array(inv_w)

    def loss_fn(model: ValueExpertV1, z_b: mx.array, zc_b: mx.array, y_b: mx.array) -> mx.array:
        logits = model(z_b, zc_b)
        per_ex = nn.losses.cross_entropy(logits, y_b, reduction="none")
        weights = w_mx[y_b]
        return mx.sum(per_ex * weights) / mx.sum(weights)

    loss_and_grad = nn.value_and_grad(critic, loss_fn)
    bs = 128
    for _epoch in range(18):
        p = np_rng.permutation(tr_idx)
        for s in range(0, len(p), bs):
            b = p[s : s + bs]
            zb = mx.array(traj["z"][b])
            zcb = mx.array(traj["z_cond"][b])
            yb = mx.array(traj["bins"][b])
            _, grads = loss_and_grad(critic, zb, zcb, yb)
            opt.update(critic, grads)
            mx.eval(critic.parameters(), opt.state)

    scores_l: list[np.ndarray] = []
    vbins = traj["bins"][val_idx]
    for s in range(0, len(val_idx), 256):
        b = val_idx[s : s + 256]
        logits = critic(mx.array(traj["z"][b]), mx.array(traj["z_cond"][b]))
        probs = mx.softmax(logits, axis=-1)
        sc = mx.sum(probs * mx.array(VALUE_WEIGHTS), axis=-1)
        mx.eval(sc)
        scores_l.append(np.asarray(sc.tolist(), dtype=np.float32))
    val_scores = np.concatenate(scores_l, axis=0)
    auc = _auc_binary(val_scores, vbins >= 3)
    spearman = _spearman_corr(val_scores, VALUE_WEIGHTS[vbins])
    _save_value_safetensors(critic, out_path)
    return critic, {
        "path": str(out_path.resolve().relative_to(repo_root())),
        "val_auc_z3_vs_rest": auc,
        "val_spearman_quality": spearman,
    }


def _train_latent_flow_v2(
    traj: dict[str, np.ndarray],
    out_path: Path,
    base_flow: LatentFlowV1,
    seed: int = 202,
) -> tuple[LatentFlowV1, dict[str, Any]]:
    mx.random.seed(seed)
    np_rng = np.random.default_rng(seed)
    pos_mask = traj["bins"] >= 3
    z1_all = traj["z"][pos_mask]
    zc_all = traj["z_cond"][pos_mask]

    flow = LatentFlowV1(z_dim=Z_DIM, t_dim=16, hidden_dim=384, n_steps=8)
    flow.update(base_flow.parameters())
    mx.eval(flow.parameters())
    opt = optim.AdamW(learning_rate=2.5e-4, weight_decay=1e-4)

    def loss_fn(
        model: LatentFlowV1, z0: mx.array, z1: mx.array, zc: mx.array, t: mx.array
    ) -> mx.array:
        t_col = t[:, None]
        zt = (1.0 - t_col) * z0 + t_col * z1
        t_emb = mx.array(_time_sin_cos_np(np.asarray(t.tolist(), dtype=np.float32), model.t_dim))
        pred = model(zt, zc, t_emb)
        target = z1 - z0
        return mx.mean((pred - target) ** 2)

    loss_and_grad = nn.value_and_grad(flow, loss_fn)
    n_pos = len(z1_all)
    bs = 128
    for _epoch in range(28):
        perm = np_rng.permutation(n_pos)
        for s in range(0, n_pos, bs):
            b = perm[s : s + bs]
            z1b = mx.array(z1_all[b])
            zcb = mx.array(zc_all[b])
            z0b = mx.array(np_rng.normal(0.0, 0.35, size=(len(b), Z_DIM)).astype(np.float32))
            tb = mx.array(np_rng.uniform(0.0, 1.0, size=(len(b),)).astype(np.float32))
            _, grads = loss_and_grad(flow, z0b, z1b, zcb, tb)
            opt.update(flow, grads)
            mx.eval(flow.parameters(), opt.state)

    _save_flow_safetensors(flow, out_path)
    return flow, {
        "path": str(out_path.resolve().relative_to(repo_root())),
        "positive_basins": int(n_pos),
    }


def _train_decoder_v5_recap(
    traj: dict[str, np.ndarray],
    dec_v3_path: Path,
    out_path: Path,
    seed: int = 303,
) -> tuple[LatentProgramTransformer, np.ndarray]:
    """Fine-tune `decoder_v3` with `adv_embed[0..1]` using KL anchoring against `decoder_v3`."""
    mx.random.seed(seed)
    np_rng = np.random.default_rng(seed)

    ref_dec = load_decoder_safetensors(str(dec_v3_path))
    dec = load_decoder_safetensors(str(dec_v3_path))

    class _AdvWrapper(nn.Module):
        def __init__(self, core: LatentProgramTransformer) -> None:
            super().__init__()
            self.core = core
            self.adv_embed = mx.zeros((2, Z_DIM), dtype=mx.float32)

    wrapper = _AdvWrapper(dec)
    bins = traj["bins"]
    adv_flag = (bins >= 4).astype(np.int32)
    keep_idx = np.where((bins == 0) | (bins == 2) | (bins >= 4))[0]
    opt = optim.AdamW(learning_rate=4.0e-5, weight_decay=1e-4)

    def loss_fn(
        model: _AdvWrapper,
        z_b: mx.array,
        np_b: mx.array,
        inp_b: mx.array,
        tgt_b: mx.array,
        adv_b: mx.array,
    ) -> mx.array:
        z_eff = z_b + model.adv_embed[adv_b]
        logits = model.core.forward_logits(z_eff, np_b, inp_b)
        ref_logits = mx.stop_gradient(ref_dec.forward_logits(z_b, np_b, inp_b))
        mask = (tgt_b != PAD_ID).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, tgt_b, reduction="none") * mask
        p_cur = mx.softmax(logits, axis=-1)
        p_ref = mx.softmax(ref_logits, axis=-1)
        kl = mx.sum(p_ref * (mx.log(p_ref + 1e-8) - mx.log(p_cur + 1e-8)), axis=-1) * mask
        return (mx.sum(ce) + 0.08 * mx.sum(kl)) / mx.maximum(mx.sum(mask), 1.0)

    grad_fn = nn.value_and_grad(wrapper, loss_fn)
    bs = 64
    for _epoch in range(3):
        perm = np_rng.permutation(keep_idx)
        for s in range(0, len(perm), bs):
            b = perm[s : s + bs]
            _, grads = grad_fn(
                wrapper,
                mx.array(traj["z_cond"][b]),
                mx.array(traj["num_params"][b]),
                mx.array(traj["inp"][b]),
                mx.array(traj["tgt"][b]),
                mx.array(adv_flag[b]),
            )
            opt.update(wrapper, grads)
            mx.eval(wrapper.parameters(), opt.state)

    _save_decoder_v4_safetensors(wrapper.core, wrapper.adv_embed, out_path)
    return wrapper.core, np.asarray(wrapper.adv_embed.tolist(), dtype=np.float32)


def _eval_flow_value_top4(
    decoder: LatentProgramTransformer,
    adv_high: np.ndarray,
    encoder: SpecEncoderV2,
    flow: LatentFlowV1,
    critic: ValueExpertV1,
    rows: list[dict[str, Any]],
    probes: dict[str, list[list[int]]],
    oracle: OracleClient,
    z3: BatchZ3Verifier,
    *,
    max_rows: int = 500,
    n_flow: int = 16,
    top_k: int = 4,
) -> dict[str, Any]:
    subset = rows[:max_rows]
    z_cond_all = _encode_all(encoder, subset)
    exact_pass = 0
    z3_pass = 0
    z3_queries: list[tuple[int, int, list[int], list[int]]] = []
    oracle_items: list[tuple[int, dict[str, Any]]] = []
    selected_seqs: dict[int, list[list[int]]] = {}

    for row_idx, r in enumerate(subset):
        zc = z_cond_all[row_idx]
        props = flow.sample_latents(zc, n_samples=n_flow, seed=900 + row_idx)
        probs = mx.softmax(
            critic(mx.array(props), mx.array(np.repeat(zc[None, :], n_flow, axis=0))), axis=-1
        )
        scores = mx.sum(probs * mx.array(VALUE_WEIGHTS), axis=-1)
        mx.eval(scores)
        rank = np.argsort(-np.asarray(scores.tolist(), dtype=np.float32))[:top_k]
        top_z = mx.array(props[rank] + adv_high[None, :])
        np_ = int(r["num_params"])
        seqs = decoder.decode_batch_masked(top_z, np_, temperature=0.0)
        selected_seqs[row_idx] = seqs
        cases = [{"args": a, "expect_i32": int(y)} for a, y in zip(probes[str(np_)], r["outputs"])]
        for s in seqs:
            oracle_items.append((row_idx, {"num_params": np_, "tokens": s, "cases": cases}))

    res_all = oracle.eval_tokens_batch([it for _, it in oracle_items])
    passed_rows: set[int] = set()
    for (row_idx, it), res in zip(oracle_items, res_all):
        if float(res["execute_rate"]) >= 1.0:
            passed_rows.add(row_idx)
            z3_queries.append((row_idx, it["num_params"], it["tokens"], subset[row_idx]["tokens"]))
    exact_pass = len(passed_rows)
    if z3_queries:
        verdicts = z3.verify_pairs([(n, c, t) for _, n, c, t in z3_queries])
        z3_pass = len({row_idx for (row_idx, _, _, _), ok in zip(z3_queries, verdicts) if ok})

    n = max(1, len(subset))
    return {
        "programs": len(subset),
        "oracle_budget_per_task": top_k,
        "exact_pass": exact_pass,
        "exact_rate": round(exact_pass / n, 4),
        "z3_exact": z3_pass,
        "z3_rate": round(z3_pass / n, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    root = repo_root()
    models = root / "models"
    results_dir = root / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "recap_v5_results.json"

    mx.set_default_device(mx.gpu)
    print(f"MLX default device: {mx.default_device()}", flush=True)

    probes, train_rows, _corpus_val, _ds_val, test_rows, _split_stats = prepare_datasets(
        root, seed=42, corpus_val_size=500
    )
    encoder = load_encoder_safetensors(str(models / "spec_encoder_v3.safetensors"))
    assert isinstance(encoder, SpecEncoderV2)
    decoder_v3 = load_decoder_safetensors(str(models / "decoder_v3.safetensors"))
    flow_v1 = _load_flow_safetensors(models / "latent_flow_v1.safetensors")
    value_v1 = _load_value_safetensors(models / "value_expert_v1.safetensors")

    oracle = OracleClient()
    z3 = BatchZ3Verifier()
    try:
        print("Collecting online RECAP trajectories (decoder_v3 + latent_flow_v1)...", flush=True)
        traj, _ = _collect_recap_trajectories(
            train_rows, probes, encoder, decoder_v3, flow_v1, oracle, z3
        )
        bin_counts = {str(b): int(np.sum(traj["bins"] == b)) for b in range(VALUE_BINS)}
        print(f"RECAP trajectories: {len(traj['bins'])}, bin_counts={bin_counts}", flush=True)

        print("Training value_expert_v2 (hidden=384, balanced weights)...", flush=True)
        value_v2, value_v2_info = _train_value_expert_v2(
            traj, models / "value_expert_v2.safetensors"
        )
        print(f"value_expert_v2 metrics: {value_v2_info}", flush=True)

        print("Training latent_flow_v2 over Z3-verified basins...", flush=True)
        flow_v2, flow_v2_info = _train_latent_flow_v2(
            traj, models / "latent_flow_v2.safetensors", flow_v1
        )
        print(f"latent_flow_v2 metrics: {flow_v2_info}", flush=True)

        print("Training decoder_v5 (RECAP KL-anchored advantage fine-tune)...", flush=True)
        decoder_v5, adv_emb = _train_decoder_v5_recap(
            traj, models / "decoder_v3.safetensors", models / "decoder_v5.safetensors"
        )

        print("Evaluating v0.7.0 vs v0.8.0 RECAP on held-out dataset_v2 test (500)...", flush=True)
        dec_v3_metrics = _eval_decoder_with_adv(
            decoder_v3, np.zeros((Z_DIM,), dtype=np.float32), encoder, test_rows, probes, oracle, z3
        )
        dec_v5_high_metrics = _eval_decoder_with_adv(
            decoder_v5, adv_emb[1], encoder, test_rows, probes, oracle, z3
        )
        flow_v1_metrics = _eval_flow_value_top4(
            decoder_v3,
            np.zeros((Z_DIM,), dtype=np.float32),
            encoder,
            flow_v1,
            value_v1,
            test_rows,
            probes,
            oracle,
            z3,
        )
        flow_v2_metrics = _eval_flow_value_top4(
            decoder_v3,
            np.zeros((Z_DIM,), dtype=np.float32),
            encoder,
            flow_v2,
            value_v2,
            test_rows,
            probes,
            oracle,
            z3,
        )
        flow_v2_dec5_metrics = _eval_flow_value_top4(
            decoder_v5, adv_emb[1], encoder, flow_v2, value_v2, test_rows, probes, oracle, z3
        )
    finally:
        oracle.close()

    promote_value_v2 = bool(value_v2_info["val_auc_z3_vs_rest"] > 0.7906)
    promote_flow_v2 = bool(flow_v2_metrics["z3_rate"] > flow_v1_metrics["z3_rate"])
    promote_decoder_v5 = bool(
        dec_v5_high_metrics["greedy_z3_rate"] > dec_v3_metrics["greedy_z3_rate"]
    )

    out = {
        "schema_version": 1,
        "dataset": {
            "trajectories": len(traj["bins"]),
            "bin_counts": bin_counts,
            "heldout_test_programs": 500,
        },
        "value_expert_v2": value_v2_info,
        "latent_flow_v2": flow_v2_info,
        "heldout_comparison": {
            "decoder_v3_baseline": dec_v3_metrics,
            "decoder_v5_adv_high": dec_v5_high_metrics,
            "flow16_v1_value_v1_dec3": flow_v1_metrics,
            "flow16_v2_value_v2_dec3": flow_v2_metrics,
            "flow16_v2_value_v2_dec5": flow_v2_dec5_metrics,
        },
        "promotion": {
            "promote_value_v2": promote_value_v2,
            "promote_flow_v2": promote_flow_v2,
            "promote_decoder_v5": promote_decoder_v5,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
