"""Hybrid LPN-style gradient search + SMC particle decoding + CEM in z in R^256."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from latent_search import _score_candidate, cem_latent_search, encode_initial_z
from model import (
    MAX_SPEC_PAIRS,
    LatentProgramTransformer,
    NeuralExecutionSurrogate,
    SpecEncoder,
    SpecEncoderV2,
    encode_arg_feats,
    encode_target_outputs,
)
from oracle_client import OracleClient
from vocab import EMBEDDING_DIM


@dataclass
class HybridSearchResult:
    solved: bool
    execute_rate: float
    tokens: list[int]
    z: list[float]
    evaluations: int
    stage_solved: str  # "greedy" | "grad_smc" | "cem" | "unsolved"


def gradient_warmstart_z(
    surrogate: NeuralExecutionSurrogate,
    z_init: np.ndarray,
    num_params: int,
    cases: list[dict],
    *,
    steps: int = 24,
    lr: float = 0.12,
    n_restarts: int = 4,
    seed: int = 0,
) -> np.ndarray:
    """Run LPN-style Adam gradient descent on z using the differentiable surrogate E_phi."""
    rng = np.random.default_rng(seed)
    B = max(1, n_restarts)
    starts = [z_init.astype(np.float32)]
    for _ in range(1, B):
        eps = rng.normal(0.0, 0.35, size=(EMBEDDING_DIM,)).astype(np.float32)
        starts.append(np.clip(z_init + eps, -3.5, 3.5))
    z_np = np.stack(starts, axis=0)

    args_list = [c["args"] for c in cases]
    outputs = [int(c["expect_i32"]) for c in cases]
    af, pm = encode_arg_feats(num_params, args_list, MAX_SPEC_PAIRS)
    tslog, tbits = encode_target_outputs(outputs, MAX_SPEC_PAIRS)

    af_mx = mx.broadcast_to(mx.array(af[None, ...]), (B, MAX_SPEC_PAIRS, af.shape[-1]))
    pm_mx = mx.broadcast_to(mx.array(pm[None, ...]), (B, MAX_SPEC_PAIRS))
    tslog_mx = mx.broadcast_to(mx.array(tslog[None, ...]), (B, MAX_SPEC_PAIRS))
    tbits_mx = mx.broadcast_to(mx.array(tbits[None, ...]), (B, MAX_SPEC_PAIRS, tbits.shape[-1]))
    np_mx = mx.full((B,), num_params, dtype=mx.int32)
    z_anchor = mx.broadcast_to(mx.array(z_init.astype(np.float32)[None, :]), (B, EMBEDDING_DIM))

    def per_item_loss(z_cur: mx.array) -> tuple[mx.array, mx.array]:
        pslog, pbits = surrogate(z_cur, np_mx, af_mx)
        denom = mx.maximum(pm_mx.sum(axis=1), 1.0)
        diff = pslog - tslog_mx
        abs_d = mx.abs(diff)
        huber = mx.where(abs_d < 0.05, 0.5 * diff * diff / 0.05, abs_d - 0.025)
        l_s = (huber * pm_mx).sum(axis=1) / denom
        bce = mx.maximum(pbits, 0.0) - pbits * tbits_mx + mx.log(1.0 + mx.exp(-mx.abs(pbits)))
        l_b = (bce.mean(axis=-1) * pm_mx).sum(axis=1) / denom
        reg = 0.025 * mx.mean((z_cur - z_anchor) ** 2, axis=1)
        vec_loss = 4.0 * l_s + 0.5 * l_b + reg
        return vec_loss.sum(), vec_loss

    val_and_grad = mx.value_and_grad(lambda zc: per_item_loss(zc)[0])
    z_cur = mx.array(z_np)
    m = mx.zeros_like(z_cur)
    v = mx.zeros_like(z_cur)
    best_z = z_np.copy()
    best_losses = np.full((B,), 1e9, dtype=np.float64)

    for step in range(1, steps + 1):
        loss_scalar, grad = val_and_grad(z_cur)
        pslog, pbits = surrogate(z_cur, np_mx, af_mx)
        # Integrity check: guard against non-finite divergence (TTT/gradient failure guard)
        mx.eval(loss_scalar, grad, pslog, pbits)
        if not math.isfinite(float(loss_scalar.item())):
            break

        _, vec_l = per_item_loss(z_cur)
        mx.eval(vec_l)
        cur_losses = np.asarray(vec_l.tolist(), dtype=np.float64)
        z_host = np.asarray(z_cur.tolist(), dtype=np.float32)
        for b in range(B):
            if math.isfinite(cur_losses[b]) and cur_losses[b] < best_losses[b]:
                best_losses[b] = cur_losses[b]
                best_z[b] = z_host[b]

        gnorm = mx.sqrt(mx.maximum(mx.sum(grad * grad, axis=1, keepdims=True), 1e-12))
        grad = mx.where(gnorm > 1.0, grad / gnorm, grad)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * (grad * grad)
        m_hat = m / (1.0 - 0.9**step)
        v_hat = v / (1.0 - 0.999**step)
        z_cur = mx.clip(z_cur - lr * m_hat / (mx.sqrt(v_hat) + 1e-6), -4.0, 4.0)

    order = np.argsort(best_losses)
    return best_z[order]


def hybrid_latent_search(
    encoder: SpecEncoder | SpecEncoderV2,
    decoder: LatentProgramTransformer,
    surrogate: NeuralExecutionSurrogate,
    oracle: OracleClient,
    num_params: int,
    cases: list[dict],
    *,
    grad_steps: int = 24,
    smc_particles: int = 24,
    cem_pop_size: int = 64,
    cem_elite_k: int = 8,
    cem_max_iters: int = 20,
    seed: int = 0,
) -> HybridSearchResult:
    """Two-stage hybrid inference: SpecEncoder -> Surrogate Gradient Warm-Start + SMC -> CEM."""
    z0 = encode_initial_z(encoder, num_params, cases)
    seen: dict[tuple[int, ...], tuple[tuple[float, float, float], list[float]]] = {}
    total_evals = 0

    def eval_candidates(
        cands: list[tuple[list[int], list[float]]],
    ) -> tuple[list[int], list[float], tuple[float, float, float]] | None:
        nonlocal total_evals
        unique_items = []
        unique_pairs = []
        for toks, zv in cands:
            k = tuple(toks)
            if k not in seen:
                seen[k] = ((-1.0, -1e9, -1e6), zv)
                unique_items.append(
                    {"num_params": num_params, "tokens": toks, "cases": cases, "fuel": 50_000}
                )
                unique_pairs.append((toks, zv))
        if not unique_items:
            return None
        res_list = oracle.eval_tokens_batch(unique_items)
        total_evals += len(unique_items)
        best: tuple[list[int], list[float], tuple[float, float, float]] | None = None
        for (toks, zv), res in zip(unique_pairs, res_list):
            sc = _score_candidate(res, cases, len(toks))
            seen[tuple(toks)] = (sc, zv)
            if best is None or sc > best[2]:
                best = (toks, zv, sc)
        return best

    # 1. Greedy prior
    g_tok = decoder.decode_batch_masked(mx.array(z0[None, :]), num_params, temperature=0.0)[0]
    best = eval_candidates([(g_tok, z0.tolist())])
    if best is not None and best[2][0] >= 1.0:
        return HybridSearchResult(True, 1.0, best[0], best[1], total_evals, "greedy")

    # 2. Gradient warm-start on differentiable NeuralExecutionSurrogate + SMC particles
    z_grads = gradient_warmstart_z(surrogate, z0, num_params, cases, steps=grad_steps, seed=seed)
    warm_cands: list[tuple[list[int], list[float]]] = []
    grad_toks = decoder.decode_batch_masked(mx.array(z_grads), num_params, temperature=0.0)
    for idx, t in enumerate(grad_toks):
        warm_cands.append((t, z_grads[idx].tolist()))
    smc_out = decoder.decode_smc_masked(
        mx.array(z_grads[0][None, :]),
        num_params,
        num_particles=smc_particles,
        temperature=0.9,
        seed=seed,
    )
    for t, _w in smc_out:
        warm_cands.append((t, z_grads[0].tolist()))

    best2 = eval_candidates(warm_cands)
    if best2 is not None and (best is None or best2[2] > best[2]):
        best = best2
    if best is not None and best[2][0] >= 1.0:
        return HybridSearchResult(True, 1.0, best[0], best[1], total_evals, "grad_smc")

    # 3. Exact derivative-free CEM refinement initialized from best warm-start z
    init_cem = np.asarray(best[1], dtype=np.float32) if best is not None else z_grads[0]
    sr = cem_latent_search(
        decoder,
        oracle,
        num_params,
        cases,
        init_z=init_cem,
        pop_size=cem_pop_size,
        elite_k=cem_elite_k,
        max_iters=cem_max_iters,
        init_sigma=0.75,
        seed=seed + 7,
    )
    total_evals += sr.evaluations
    if sr.solved:
        return HybridSearchResult(True, 1.0, sr.tokens, sr.z, total_evals, "cem")

    final_toks = sr.tokens if (best is None or sr.execute_rate >= best[2][0]) else best[0]
    final_z = sr.z if (best is None or sr.execute_rate >= best[2][0]) else best[1]
    final_rate = max(sr.execute_rate, best[2][0] if best is not None else 0.0)
    return HybridSearchResult(False, final_rate, final_toks, final_z, total_evals, "unsolved")
