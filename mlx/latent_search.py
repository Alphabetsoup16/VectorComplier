"""Cross-Entropy Method (CEM) latent program search in z in R^256.

Combines Apple Silicon MLX batched stack-masked decoding with in-process
WebAssembly execution via ``vectorc serve-oracle``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from model import MAX_SPEC_PAIRS, LatentProgramTransformer, SpecEncoder, encode_spec_pairs
from oracle_client import OracleClient
from vocab import EMBEDDING_DIM


@dataclass
class SearchResult:
    solved: bool
    execute_rate: float
    tokens: list[int]
    z: list[float]
    iterations: int
    evaluations: int


def _score_candidate(res: dict, cases: list[dict], token_len: int) -> tuple[float, float, float]:
    ex_rate = float(res.get("execute_rate", 0.0))
    outs = res.get("outputs", [])
    if not res.get("compile_ok") or len(outs) != len(cases):
        return (ex_rate, -1e6, -float(token_len))
    err_sum = 0.0
    for got, case in zip(outs, cases):
        if got is None:
            err_sum += 50.0
        else:
            err_sum += math.log1p(abs(int(got) - int(case["expect_i32"])))
    mean_err = err_sum / max(1, len(cases))
    return (ex_rate, -mean_err, -float(token_len))


def cem_latent_search(
    decoder: LatentProgramTransformer,
    oracle: OracleClient,
    num_params: int,
    cases: list[dict],
    *,
    init_z: np.ndarray | None = None,
    pop_size: int = 96,
    elite_k: int = 12,
    max_iters: int = 35,
    init_sigma: float = 0.85,
    seed: int = 0,
    hindsight_sink: set[tuple[int, tuple[int, ...]]] | None = None,
) -> SearchResult:
    rng = np.random.default_rng(seed)
    mu = (
        init_z.astype(np.float32).copy()
        if init_z is not None
        else np.zeros((EMBEDDING_DIM,), dtype=np.float32)
    )
    sigma = np.full((EMBEDDING_DIM,), init_sigma, dtype=np.float32)

    best_score = (-1.0, -1e9, -1e6)
    best_tokens: list[int] = []
    best_z = mu.copy()
    best_ex_rate = 0.0
    total_evals = 0
    seen_programs: dict[tuple[int, ...], dict] = {}

    for it in range(1, max_iters + 1):
        noise = rng.normal(0.0, 1.0, size=(pop_size - 1, EMBEDDING_DIM)).astype(np.float32)
        pop = np.vstack([mu[None, :], mu[None, :] + noise * sigma[None, :]])
        pop = np.clip(pop, -4.0, 4.0)

        decoded = decoder.decode_batch_masked(mx.array(pop), num_params, temperature=0.0)

        uncached_idx: list[int] = []
        uncached_items: list[dict] = []
        results: list[dict | None] = [None] * pop_size

        for idx, toks in enumerate(decoded):
            key = tuple(toks)
            if key in seen_programs:
                results[idx] = seen_programs[key]
            else:
                uncached_idx.append(idx)
                uncached_items.append(
                    {"num_params": num_params, "tokens": toks, "cases": cases, "fuel": 50_000}
                )

        if uncached_items:
            eval_out = oracle.eval_tokens_batch(uncached_items)
            total_evals += len(uncached_items)
            for idx, res in zip(uncached_idx, eval_out):
                tkey = tuple(decoded[idx])
                seen_programs[tkey] = res
                results[idx] = res
                if hindsight_sink is not None and res.get("compile_ok"):
                    hindsight_sink.add((num_params, tkey))

        scored: list[tuple[tuple[float, float, float], int]] = []
        for idx, res in enumerate(results):
            assert res is not None
            sc = _score_candidate(res, cases, len(decoded[idx]))
            scored.append((sc, idx))
            if sc > best_score:
                best_score = sc
                best_tokens = decoded[idx]
                best_z = pop[idx].copy()
                best_ex_rate = float(res.get("execute_rate", 0.0))

        if best_ex_rate >= 1.0:
            return SearchResult(
                solved=True,
                execute_rate=1.0,
                tokens=best_tokens,
                z=best_z.tolist(),
                iterations=it,
                evaluations=total_evals,
            )

        scored.sort(key=lambda pair: pair[0], reverse=True)
        elite_indices = [idx for _, idx in scored[:elite_k]]
        elite_z = pop[elite_indices]
        mu = 0.7 * elite_z.mean(axis=0) + 0.3 * mu
        new_std = elite_z.std(axis=0) + 0.08
        sigma = np.clip(0.7 * new_std + 0.3 * sigma, 0.08, 0.85)

    return SearchResult(
        solved=False,
        execute_rate=best_ex_rate,
        tokens=best_tokens,
        z=best_z.tolist(),
        iterations=max_iters,
        evaluations=total_evals,
    )


def encode_initial_z(encoder: SpecEncoder, num_params: int, cases: list[dict]) -> np.ndarray:
    pairs = [(c["args"], int(c["expect_i32"])) for c in cases]
    f, m = encode_spec_pairs(num_params, pairs, MAX_SPEC_PAIRS)
    z = encoder(mx.array(f[None, ...]), mx.array(m[None, ...]), mx.array([num_params], dtype=mx.int32))
    mx.eval(z)
    return np.asarray(z[0].tolist(), dtype=np.float32)
