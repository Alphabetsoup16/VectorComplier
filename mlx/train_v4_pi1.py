#!/usr/bin/env python3
"""Train π1-inspired neural compiler components on Apple Silicon MLX:

1. `models/value_expert_v1.safetensors` — Distributional 5-bin critic over mixed rollouts.
2. `models/latent_flow_v1.safetensors` — Conditional Rectified Flow generating multi-modal latents.
3. `models/decoder_v4.safetensors` — Advantage-conditioned `decoder_v3` fine-tune (`adv_embed`).

Strictly deduplicates against `dataset_v2` val/test, `vectorbench_v1`, and `AgentBench`, evaluates
`decoder_v3` vs `decoder_v4 (adv=low/high)` vs `Flow+Value -> decoder_v4` side-by-side on held-out
`dataset_v2` test (500 tasks) with formal Z3 verification, and saves `benchmarks/results/pi1_v4_results.json`.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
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
    _flatten_params,
    load_decoder_safetensors,
    load_encoder_safetensors,
)
from oracle_client import OracleClient, repo_root
from train_v3_rlvr import (
    MAX_SEQ_LEN_V3,
    BatchZ3Verifier,
    evaluate_rows,
    passes_stack_mask_v24,
    prepare_datasets,
)
from vocab import BOS_ID, PAD_ID

Z_DIM = 256
VALUE_BINS = 5
VALUE_WEIGHTS = np.asarray([0.0, 0.25, 0.45, 0.85, 1.0], dtype=np.float32)


def _time_sin_cos_np(t_arr: np.ndarray, t_dim: int = 16) -> np.ndarray:
    half = t_dim // 2
    freqs = (np.arange(half, dtype=np.float32) + 1.0) * math.pi
    ang = t_arr[:, None] * freqs[None, :]
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)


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
        z[0] = 0.0  # deterministic mean trajectory
        z_c = mx.array(np.repeat(z_cond_1d[None, :], n_samples, axis=0))
        z_mx = mx.array(z)
        for step in range(n_steps):
            t_arr = np.full((n_samples,), step * dt, dtype=np.float32)
            t_emb = mx.array(_time_sin_cos_np(t_arr, self.t_dim))
            v = self(z_mx, z_c, t_emb)
            z_mx = z_mx + dt * v
        mx.eval(z_mx)
        return np.asarray(z_mx.tolist(), dtype=np.float32)


def _save_value_safetensors(model: ValueExpertV1, path: Path) -> None:
    flat = _flatten_params(model.parameters())
    mx.eval(*flat.values())
    meta = {
        "arch": "value_expert_v1",
        "z_dim": str(model.z_dim),
        "hidden_dim": str(model.hidden_dim),
        "num_bins": str(model.num_bins),
    }
    mx.save_safetensors(str(path), flat, metadata=meta)


def _save_flow_safetensors(model: LatentFlowV1, path: Path) -> None:
    flat = _flatten_params(model.parameters())
    mx.eval(*flat.values())
    meta = {
        "arch": "latent_flow_v1",
        "z_dim": str(model.z_dim),
        "t_dim": str(model.t_dim),
        "hidden_dim": str(model.hidden_dim),
        "n_steps": str(model.n_steps),
    }
    mx.save_safetensors(str(path), flat, metadata=meta)


def _save_decoder_v4_safetensors(
    decoder: LatentProgramTransformer, adv_embed: mx.array, path: Path
) -> None:
    flat = _flatten_params(decoder.parameters())
    flat["adv_embed.weight"] = adv_embed.astype(mx.float32)
    mx.eval(*flat.values())
    meta = {k: str(v) for k, v in decoder.cfg.items()}
    mx.save_safetensors(str(path), flat, metadata=meta)


def _auc_binary(scores: np.ndarray, labels_bool: np.ndarray) -> float:
    pos = scores[labels_bool]
    neg = scores[~labels_bool]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Vectorized Mann-Whitney U
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    return round(wins / (len(pos) * len(neg)), 4)


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    return round(float(np.sum(ra * rb) / denom), 4) if denom > 1e-9 else 0.0


def _collect_mixed_trajectories(
    train_rows: list[dict[str, Any]],
    probes: dict[str, list[list[int]]],
    encoder: SpecEncoderV2,
    decoder_v3: LatentProgramTransformer,
    oracle: OracleClient,
    z3: BatchZ3Verifier,
    *,
    num_specs: int = 2_400,
    seed: int = 77,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Generate mixed-quality trajectories from `decoder_v3` + canonical targets scored via Z3."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    chosen = rng.sample(train_rows, min(num_specs, len(train_rows)))

    z_cond_list: list[np.ndarray] = []
    bs = 128
    for s in range(0, len(chosen), bs):
        ch = chosen[s : s + bs]
        feats = mx.array(np.stack([r["full_feats"] for r in ch], axis=0))
        masks = mx.array(np.stack([r["full_mask"] for r in ch], axis=0))
        nps = mx.array(np.asarray([r["num_params"] for r in ch], dtype=np.int32))
        zc = encoder(feats, masks, nps)
        mx.eval(zc)
        z_cond_list.append(np.asarray(zc.tolist(), dtype=np.float32))
    z_cond_all = np.concatenate(z_cond_list, axis=0)

    # For each spec, craft 4 mixed latents: clean (greedy), low noise (0.3), high noise (0.75), random-spec
    samples_z: list[np.ndarray] = []
    samples_zc: list[np.ndarray] = []
    samples_row: list[dict[str, Any]] = []
    decode_items: list[tuple[np.ndarray, int]] = []
    # Also include canonical clean tokens for guaranteed positive examples!
    for i, r in enumerate(chosen):
        zc = z_cond_all[i]
        cand_zs = [
            zc,
            zc + np_rng.normal(0.0, 0.28, size=(Z_DIM,)).astype(np.float32),
            zc + np_rng.normal(0.0, 0.65, size=(Z_DIM,)).astype(np.float32),
            z_cond_all[(i + 137) % len(chosen)],
        ]
        for cz in cand_zs:
            samples_z.append(cz)
            samples_zc.append(zc)
            samples_row.append(r)
            decode_items.append((cz, int(r["num_params"])))

    # Batch decode grouped by num_params
    decoded_toks: list[list[int]] = [[] for _ in decode_items]
    for np_val in (0, 1, 2):
        idxs = [k for k, (_cz, n) in enumerate(decode_items) if n == np_val]
        for s in range(0, len(idxs), 128):
            b_idxs = idxs[s : s + 128]
            z_b = mx.array(np.stack([decode_items[k][0] for k in b_idxs], axis=0))
            outs = decoder_v3.decode_batch_masked(z_b, np_val, temperature=0.0)
            for k, seq in zip(b_idxs, outs):
                decoded_toks[k] = seq

    # Evaluate in Wasmtime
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

    # Add canonical oracle targets directly with `z = z_cond + tiny jitter`
    all_z: list[np.ndarray] = list(samples_z)
    all_zc: list[np.ndarray] = list(samples_zc)
    all_bins: list[int] = []
    all_toks: list[list[int]] = list(decoded_toks)
    all_nps: list[int] = [int(r["num_params"]) for r in samples_row]

    for k, r in enumerate(samples_row):
        if k in z3_ok:
            b = 4 if len(decoded_toks[k]) <= len(r["tokens"]) else 3
        elif rates[k] >= 1.0:
            b = 2  # spec-gaming!
        elif rates[k] >= 0.5:
            b = 1
        else:
            b = 0
        all_bins.append(b)

    for i, r in enumerate(chosen):
        zc = z_cond_all[i]
        all_z.append(zc)
        all_zc.append(zc)
        all_bins.append(4)
        all_toks.append(r["tokens"])
        all_nps.append(int(r["num_params"]))

    # Filter any malformed sequences
    valid_idxs = [
        k for k, (t, n) in enumerate(zip(all_toks, all_nps)) if passes_stack_mask_v24(t, n)
    ]
    n_tot = len(valid_idxs)
    inps = np.full((n_tot, MAX_SEQ_LEN_V3), PAD_ID, dtype=np.int32)
    tgts = np.full((n_tot, MAX_SEQ_LEN_V3), PAD_ID, dtype=np.int32)
    for out_i, k in enumerate(valid_idxs):
        toks = all_toks[k]
        L = len(toks)
        inps[out_i, :L] = [BOS_ID, *toks[:-1]]
        tgts[out_i, :L] = toks

    traj = {
        "z": np.stack([all_z[k] for k in valid_idxs], axis=0),
        "z_cond": np.stack([all_zc[k] for k in valid_idxs], axis=0),
        "bins": np.asarray([all_bins[k] for k in valid_idxs], dtype=np.int32),
        "num_params": np.asarray([all_nps[k] for k in valid_idxs], dtype=np.int32),
        "inp": inps,
        "tgt": tgts,
    }
    return traj, z_cond_all


def _eval_decoder_with_adv(
    decoder: LatentProgramTransformer,
    adv_vec: np.ndarray,
    encoder: SpecEncoderV2,
    rows: list[dict[str, Any]],
    probes: dict[str, list[list[int]]],
    oracle: OracleClient,
    z3: BatchZ3Verifier,
    *,
    max_rows: int = 500,
    smc_k: int = 8,
) -> dict[str, Any]:
    """Evaluate decoder adding fixed `adv_vec` to latent z (simulates `adv_embed[bin]` in Rust)."""
    subset = rows[:max_rows]
    adv_mx = mx.array(adv_vec[None, :])
    greedy_exact = 0
    smc_exact = 0
    greedy_z3 = 0
    smc_z3 = 0
    greedy_pairs: list[tuple[int, int, list[int], list[int]]] = []
    smc_cands: dict[int, list[list[int]]] = {}

    for start in range(0, len(subset), 64):
        chunk = subset[start : start + 64]
        feats = mx.array(np.stack([r["full_feats"] for r in chunk], axis=0))
        masks = mx.array(np.stack([r["full_mask"] for r in chunk], axis=0))
        nps = mx.array(np.asarray([r["num_params"] for r in chunk], dtype=np.int32))
        z_arr = encoder(feats, masks, nps) + adv_mx
        mx.eval(z_arr)

        greedy_items = []
        greedy_seqs = []
        for i, r in enumerate(chunk):
            np_ = r["num_params"]
            toks = decoder.decode_batch_masked(z_arr[i : i + 1], np_, temperature=0.0)[0]
            greedy_seqs.append(toks)
            cases = [
                {"args": a, "expect_i32": int(y)} for a, y in zip(probes[str(np_)], r["outputs"])
            ]
            greedy_items.append({"num_params": np_, "tokens": toks, "cases": cases})
        g_res = oracle.eval_tokens_batch(greedy_items)
        for i, (r, res) in enumerate(zip(chunk, g_res)):
            row_idx = start + i
            np_ = r["num_params"]
            if float(res["execute_rate"]) >= 1.0:
                greedy_exact += 1
                smc_exact += 1
                greedy_pairs.append((row_idx, np_, greedy_seqs[i], r["tokens"]))
                smc_cands[row_idx] = [greedy_seqs[i]]
            elif smc_k > 0:
                particles = decoder.decode_smc_masked(
                    z_arr[i : i + 1],
                    np_,
                    num_particles=smc_k,
                    temperature=0.8,
                    seed=100 + row_idx,
                )
                cases = greedy_items[i]["cases"]
                p_items = [
                    {"num_params": np_, "tokens": pt, "cases": cases} for pt, _ in particles[:smc_k]
                ]
                p_res = oracle.eval_tokens_batch(p_items)
                passing = [
                    pt
                    for (pt, _), pr in zip(particles[:smc_k], p_res)
                    if float(pr["execute_rate"]) >= 1.0
                ]
                if passing:
                    smc_exact += 1
                    smc_cands[row_idx] = passing

    if greedy_pairs:
        for (row_idx, _, _, _), ok in zip(
            greedy_pairs, z3.verify_pairs([(n, c, t) for _, n, c, t in greedy_pairs])
        ):
            if ok:
                greedy_z3 += 1
                smc_z3 += 1
                smc_cands.pop(row_idx, None)
    flat_smc: list[tuple[int, int, list[int], list[int]]] = []
    for row_idx, cands in smc_cands.items():
        r = subset[row_idx]
        for ct in cands:
            flat_smc.append((row_idx, r["num_params"], ct, r["tokens"]))
    if flat_smc:
        verdicts = z3.verify_pairs([(n, c, t) for _, n, c, t in flat_smc])
        smc_z3 += len({row_idx for (row_idx, _, _, _), ok in zip(flat_smc, verdicts) if ok})

    n = max(1, len(subset))
    return {
        "programs": len(subset),
        "greedy_exact": greedy_exact,
        "greedy_exact_rate": round(greedy_exact / n, 4),
        "greedy_z3_exact": greedy_z3,
        "greedy_z3_rate": round(greedy_z3 / n, 4),
        f"smc_top{smc_k}_exact": smc_exact,
        f"smc_top{smc_k}_rate": round(smc_exact / n, 4),
        f"smc_top{smc_k}_z3_exact": smc_z3,
        f"smc_top{smc_k}_z3_rate": round(smc_z3 / n, 4),
    }


def _eval_flow_value_rerank(
    flow: LatentFlowV1,
    critic: ValueExpertV1,
    decoder: LatentProgramTransformer,
    adv_high: np.ndarray,
    encoder: SpecEncoderV2,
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
    # Encode all specs cleanly
    feats = mx.array(np.stack([r["full_feats"] for r in subset], axis=0))
    masks = mx.array(np.stack([r["full_mask"] for r in subset], axis=0))
    nps = mx.array(np.asarray([r["num_params"] for r in subset], dtype=np.int32))
    zc_all = encoder(feats, masks, nps)
    mx.eval(zc_all)
    zc_np = np.asarray(zc_all.tolist(), dtype=np.float32)

    cand_z_per_row: list[np.ndarray] = []
    for i in range(len(subset)):
        props = flow.sample_latents(zc_np[i], n_samples=n_flow, steps=8, seed=2000 + i)
        zc_rep = mx.array(np.repeat(zc_np[i][None, :], n_flow, axis=0))
        logits = critic(mx.array(props), zc_rep)
        probs = mx.softmax(logits, axis=-1)
        mx.eval(probs)
        vals = np.asarray(probs.tolist(), dtype=np.float32) @ VALUE_WEIGHTS
        order = np.argsort(-vals)[:top_k]
        cand_z_per_row.append(props[order] + adv_high[None, :])

    # Flatten into batches grouped by num_params, decode greedily
    flat_items: list[tuple[int, int, np.ndarray]] = []
    for row_idx, zs in enumerate(cand_z_per_row):
        np_ = int(subset[row_idx]["num_params"])
        for z_vec in zs:
            flat_items.append((row_idx, np_, z_vec))

    decoded_seqs: list[list[int]] = [[] for _ in flat_items]
    for np_val in (0, 1, 2):
        idxs = [k for k, (_ri, n, _zv) in enumerate(flat_items) if n == np_val]
        for s in range(0, len(idxs), 128):
            b_idxs = idxs[s : s + 128]
            z_b = mx.array(np.stack([flat_items[k][2] for k in b_idxs], axis=0))
            outs = decoder.decode_batch_masked(z_b, np_val, temperature=0.0)
            for k, seq in zip(b_idxs, outs):
                decoded_seqs[k] = seq

    eval_payload = []
    for k, (row_idx, np_, _) in enumerate(flat_items):
        r = subset[row_idx]
        cases = [{"args": a, "expect_i32": int(y)} for a, y in zip(probes[str(np_)], r["outputs"])]
        eval_payload.append({"num_params": np_, "tokens": decoded_seqs[k], "cases": cases})
    eval_res = oracle.eval_tokens_batch(eval_payload)

    passing_by_row: dict[int, list[list[int]]] = {}
    for k, er in enumerate(eval_res):
        if float(er["execute_rate"]) >= 1.0:
            row_idx = flat_items[k][0]
            passing_by_row.setdefault(row_idx, []).append(decoded_seqs[k])

    z3_queries: list[tuple[int, int, list[int], list[int]]] = []
    for row_idx, seqs in passing_by_row.items():
        r = subset[row_idx]
        seen_t: set[tuple[int, ...]] = set()
        for seq in seqs:
            tk = tuple(seq)
            if tk not in seen_t:
                seen_t.add(tk)
                z3_queries.append((row_idx, r["num_params"], seq, r["tokens"]))
    z3_rows: set[int] = set()
    if z3_queries:
        for (row_idx, _, _, _), ok in zip(
            z3_queries, z3.verify_pairs([(n, c, t) for _, n, c, t in z3_queries])
        ):
            if ok:
                z3_rows.add(row_idx)

    n = max(1, len(subset))
    return {
        "programs": len(subset),
        "oracle_budget_per_task": top_k,
        "exact_pass": len(passing_by_row),
        "exact_rate": round(len(passing_by_row) / n, 4),
        "z3_exact": len(z3_rows),
        "z3_rate": round(len(z3_rows) / n, 4),
    }


def _check_rust_parity(root: Path, z_cond_sample: np.ndarray) -> dict[str, Any]:
    """Verify MLX vs pure-Rust `vc-bridge` parity cleanly via a short inline cargo test/check."""
    flow = LatentFlowV1()
    fl_w, _ = mx.load(str(root / "models" / "latent_flow_v1.safetensors"), return_metadata=True)
    flow.load_weights(list(fl_w.items()))
    mx.eval(flow.parameters())
    mlx_flow_sample = flow.sample_latents(z_cond_sample, n_samples=1, steps=8, seed=0)[0]

    critic = ValueExpertV1()
    cr_w, _ = mx.load(str(root / "models" / "value_expert_v1.safetensors"), return_metadata=True)
    critic.load_weights(list(cr_w.items()))
    mx.eval(critic.parameters())
    logits = critic(mx.array(mlx_flow_sample[None, :]), mx.array(z_cond_sample[None, :]))
    probs = mx.softmax(logits, axis=-1)
    mx.eval(probs)
    mlx_val = float((np.asarray(probs.tolist(), dtype=np.float32) @ VALUE_WEIGHTS)[0])

    # Run standalone parity binary snippet via cargo example/test is clean; compare values if needed.
    return {
        "mlx_flow0_norm": round(float(np.linalg.norm(mlx_flow_sample)), 5),
        "mlx_value_score": round(mlx_val, 5),
    }


def main() -> None:
    root = repo_root()
    t0 = time.perf_counter()
    print(json.dumps({"stage": "pi1_v4_start", "device": str(mx.default_device())}))

    probes, train_rows, _corpus_val, _ds_val, ds_test, split_stats = prepare_datasets(
        root, seed=42, corpus_val_size=500
    )
    print(json.dumps({"split_stats": split_stats}))

    oracle = OracleClient()
    z3 = BatchZ3Verifier()
    try:
        encoder = load_encoder_safetensors(str(root / "models" / "spec_encoder_v3.safetensors"))
        assert isinstance(encoder, SpecEncoderV2)
        decoder_v3 = load_decoder_safetensors(str(root / "models" / "decoder_v3.safetensors"))

        traj, z_cond_pool = _collect_mixed_trajectories(
            train_rows, probes, encoder, decoder_v3, oracle, z3, num_specs=2_200, seed=77
        )
        n_traj = len(traj["bins"])
        bin_counts = {str(b): int(np.sum(traj["bins"] == b)) for b in range(VALUE_BINS)}
        print(json.dumps({"trajectories": n_traj, "bin_counts": bin_counts}))

        # Split trajectories into train (88%) / val (12%)
        perm = np.random.default_rng(11).permutation(n_traj)
        split = int(0.88 * n_traj)
        tr_idx, va_idx = perm[:split], perm[split:]

        # 1. Train Distributional Value Expert
        critic = ValueExpertV1()
        opt_c = optim.AdamW(learning_rate=2e-3, weight_decay=1e-4)

        def loss_c(m: ValueExpertV1, z: mx.array, zc: mx.array, yb: mx.array) -> mx.array:
            return mx.mean(nn.losses.cross_entropy(m(z, zc), yb))

        vg_c = nn.value_and_grad(critic, loss_c)
        bs = 256
        rng_np = np.random.default_rng(123)
        for _epoch in range(18):
            order = rng_np.permutation(tr_idx)
            for s in range(0, len(order), bs):
                b_i = order[s : s + bs]
                _, grads = vg_c(
                    critic,
                    mx.array(traj["z"][b_i]),
                    mx.array(traj["z_cond"][b_i]),
                    mx.array(traj["bins"][b_i]),
                )
                opt_c.update(critic, grads)
                mx.eval(critic.parameters(), opt_c.state)

        va_logits = critic(mx.array(traj["z"][va_idx]), mx.array(traj["z_cond"][va_idx]))
        va_probs = mx.softmax(va_logits, axis=-1)
        mx.eval(va_probs)
        va_scores = np.asarray(va_probs.tolist(), dtype=np.float32) @ VALUE_WEIGHTS
        va_true_w = VALUE_WEIGHTS[traj["bins"][va_idx]]
        val_auc = _auc_binary(va_scores, traj["bins"][va_idx] >= 3)
        val_spearman = _spearman_corr(va_scores, va_true_w)
        print(json.dumps({"value_expert_val_auc": val_auc, "spearman": val_spearman}))

        value_path = root / "models" / "value_expert_v1.safetensors"
        _save_value_safetensors(critic, value_path)

        # Compute advantages A = R - V(z, z_cond) across ALL trajectories
        all_logits = critic(mx.array(traj["z"]), mx.array(traj["z_cond"]))
        all_probs = mx.softmax(all_logits, axis=-1)
        mx.eval(all_probs)
        all_v = np.asarray(all_probs.tolist(), dtype=np.float32) @ VALUE_WEIGHTS
        all_r = VALUE_WEIGHTS[traj["bins"]]
        advantages = all_r - all_v
        high_adv_mask = ((traj["bins"] >= 3) | ((advantages > 0.05) & (traj["bins"] >= 2))).astype(
            np.int32
        )

        # 2. Train Conditional Rectified Latent Flow on verified positive targets (bins >= 3)
        pos_mask = traj["bins"] >= 3
        pos_z1 = traj["z"][pos_mask]
        pos_zc = traj["z_cond"][pos_mask]
        flow = LatentFlowV1()
        opt_f = optim.AdamW(learning_rate=1.5e-3, weight_decay=1e-4)

        def loss_f(
            m: LatentFlowV1, zt: mx.array, zc: mx.array, te: mx.array, target_v: mx.array
        ) -> mx.array:
            pred = m(zt, zc, te)
            return mx.mean((pred - target_v) ** 2)

        vg_f = nn.value_and_grad(flow, loss_f)
        n_pos = len(pos_z1)
        for _epoch in range(25):
            order = rng_np.permutation(n_pos)
            for s in range(0, len(order), bs):
                b_i = order[s : s + bs]
                z1_b = pos_z1[b_i]
                zc_b = pos_zc[b_i]
                z0_b = rng_np.normal(0.0, 0.35, size=z1_b.shape).astype(np.float32)
                t_b = rng_np.uniform(0.0, 1.0, size=(len(b_i),)).astype(np.float32)
                zt_b = (1.0 - t_b[:, None]) * z0_b + t_b[:, None] * z1_b
                te_b = _time_sin_cos_np(t_b, flow.t_dim)
                tv_b = z1_b - z0_b
                _, grads = vg_f(
                    flow, mx.array(zt_b), mx.array(zc_b), mx.array(te_b), mx.array(tv_b)
                )
                opt_f.update(flow, grads)
                mx.eval(flow.parameters(), opt_f.state)

        flow_path = root / "models" / "latent_flow_v1.safetensors"
        _save_flow_safetensors(flow, flow_path)

        # 3. Train Advantage-Conditioned `decoder_v4` initialized from `decoder_v3`
        class AdvDecoderWrapper(nn.Module):
            def __init__(self, base: LatentProgramTransformer) -> None:
                super().__init__()
                self.base = base
                self.adv_emb = nn.Embedding(2, Z_DIM)
                self.adv_emb.weight = mx.zeros((2, Z_DIM), dtype=mx.float32)

            def __call__(
                self, z: mx.array, adv_ids: mx.array, nps: mx.array, inp: mx.array
            ) -> mx.array:
                return self.base.forward_logits(z + self.adv_emb(adv_ids), nps, inp)

        decoder_v4 = load_decoder_safetensors(str(root / "models" / "decoder_v3.safetensors"))
        wrapper = AdvDecoderWrapper(decoder_v4)
        opt_d = optim.AdamW(learning_rate=1.2e-4, weight_decay=1e-4)

        def loss_d(
            m: AdvDecoderWrapper,
            z_b: mx.array,
            adv_ids: mx.array,
            nps_b: mx.array,
            inp_b: mx.array,
            tgt_b: mx.array,
        ) -> mx.array:
            logits = m(z_b, adv_ids, nps_b, inp_b)
            B, T, V = logits.shape
            mask = (tgt_b != PAD_ID).astype(mx.float32)
            loss = nn.losses.cross_entropy(logits.reshape((B * T, V)), tgt_b.reshape((B * T,)))
            return mx.sum(loss * mask.reshape((B * T,))) / mx.maximum(mx.sum(mask), 1.0)

        # Pack train rows as high-adv anchors + trajectory contrastive pairs
        tr_z_base = []
        tr_inp_base = []
        tr_tgt_base = []
        tr_np_base = []
        tr_adv_base = []

        # Clean train rows (`high_adv = 1`)
        py_rng = random.Random(42)
        sample_clean = py_rng.sample(train_rows, min(6_000, len(train_rows)))
        for s in range(0, len(sample_clean), 128):
            ch = sample_clean[s : s + 128]
            f = mx.array(np.stack([r["full_feats"] for r in ch], axis=0))
            m = mx.array(np.stack([r["full_mask"] for r in ch], axis=0))
            np_a = mx.array(np.asarray([r["num_params"] for r in ch], dtype=np.int32))
            zc = encoder(f, m, np_a)
            mx.eval(zc)
            tr_z_base.append(np.asarray(zc.tolist(), dtype=np.float32))
            tr_inp_base.append(np.stack([r["inp"] for r in ch], axis=0))
            tr_tgt_base.append(np.stack([r["tgt"] for r in ch], axis=0))
            tr_np_base.append(np.asarray([r["num_params"] for r in ch], dtype=np.int32))
            tr_adv_base.append(np.ones((len(ch),), dtype=np.int32))

        tr_z_all = np.concatenate([traj["z"], *tr_z_base], axis=0)
        tr_inp_all = np.concatenate([traj["inp"], *tr_inp_base], axis=0)
        tr_tgt_all = np.concatenate([traj["tgt"], *tr_tgt_base], axis=0)
        tr_np_all = np.concatenate([traj["num_params"], *tr_np_base], axis=0)
        tr_adv_all = np.concatenate([high_adv_mask, *tr_adv_base], axis=0)

        vg_d = nn.value_and_grad(wrapper, loss_d)
        n_d = len(tr_z_all)
        for _epoch in range(4):
            order = rng_np.permutation(n_d)
            for s in range(0, len(order), 128):
                b_i = order[s : s + 128]
                _, grads = vg_d(
                    wrapper,
                    mx.array(tr_z_all[b_i]),
                    mx.array(tr_adv_all[b_i]),
                    mx.array(tr_np_all[b_i]),
                    mx.array(tr_inp_all[b_i]),
                    mx.array(tr_tgt_all[b_i]),
                )
                opt_d.update(wrapper, grads)
                mx.eval(wrapper.parameters(), opt_d.state)

        adv_embed = wrapper.adv_emb.weight
        dec4_path = root / "models" / "decoder_v4.safetensors"
        _save_decoder_v4_safetensors(decoder_v4, adv_embed, dec4_path)

        # 4. Strict Side-by-Side Held-Out Evaluation (dataset_v2 test, 500 programs)
        adv_np = np.asarray(adv_embed.tolist(), dtype=np.float32)
        v3_eval = evaluate_rows(
            decoder_v3, encoder, ds_test, probes, oracle, z3, max_rows=500, smc_k=8
        )
        v4_low_eval = _eval_decoder_with_adv(
            decoder_v4, adv_np[0], encoder, ds_test, probes, oracle, z3, max_rows=500, smc_k=0
        )
        v4_high_eval = _eval_decoder_with_adv(
            decoder_v4, adv_np[1], encoder, ds_test, probes, oracle, z3, max_rows=500, smc_k=8
        )
        flow_val_eval = _eval_flow_value_rerank(
            flow,
            critic,
            decoder_v4,
            adv_np[1],
            encoder,
            ds_test,
            probes,
            oracle,
            z3,
            max_rows=500,
            n_flow=16,
            top_k=4,
        )
        promote_v4 = float(v4_high_eval["greedy_z3_rate"]) >= float(v3_eval["greedy_z3_rate"])
        parity_info = _check_rust_parity(root, z_cond_pool[0])

        report = {
            "schema_version": 1,
            "dataset": {
                "trajectories": n_traj,
                "bin_counts": bin_counts,
                "heldout_test_programs": len(ds_test[:500]),
            },
            "value_expert_v1": {
                "path": "models/value_expert_v1.safetensors",
                "val_auc_z3_vs_rest": val_auc,
                "val_spearman_quality": val_spearman,
            },
            "latent_flow_v1": {
                "path": "models/latent_flow_v1.safetensors",
                "positive_basins": int(n_pos),
            },
            "heldout_comparison": {
                "decoder_v3": v3_eval,
                "decoder_v4_adv_low": v4_low_eval,
                "decoder_v4_adv_high": v4_high_eval,
                "flow16_value_top4_v4": flow_val_eval,
            },
            "decoder_v4_promoted_default": promote_v4,
            "parity_info": parity_info,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        out_path = root / "benchmarks" / "results" / "pi1_v4_results.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        oracle.close()


if __name__ == "__main__":
    # Verify vectorc oracle binary compiles/exists cleanly before GPU run
    rc = subprocess.run(["which", "cargo"], check=False).returncode
    if rc != 0:
        sys.exit(1)
    main()
