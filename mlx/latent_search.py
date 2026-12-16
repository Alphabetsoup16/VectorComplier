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


def _eval_pop_cached(
    decoder: LatentProgramTransformer,
    oracle: OracleClient,
    num_params: int,
    cases: list[dict],
    pop: np.ndarray,
    seen_programs: dict[tuple[int, ...], dict],
    hindsight_sink: set[tuple[int, tuple[int, ...]]] | None = None,
) -> tuple[list[list[int]], list[dict], int]:
    decoded = decoder.decode_batch_masked(mx.array(pop), num_params, temperature=0.0)
    uncached_idx: list[int] = []
    uncached_items: list[dict] = []
    results: list[dict | None] = [None] * len(pop)
    for idx, toks in enumerate(decoded):
        key = tuple(toks)
        if key in seen_programs:
            results[idx] = seen_programs[key]
        else:
            uncached_idx.append(idx)
            uncached_items.append(
                {"num_params": num_params, "tokens": toks, "cases": cases, "fuel": 50_000}
            )
    evals_delta = 0
    if uncached_items:
        eval_out = oracle.eval_tokens_batch(uncached_items)
        evals_delta = len(uncached_items)
        for idx, res in zip(uncached_idx, eval_out):
            tkey = tuple(decoded[idx])
            seen_programs[tkey] = res
            results[idx] = res
            if hindsight_sink is not None and res.get("compile_ok"):
                hindsight_sink.add((num_params, tkey))
    return decoded, [r for r in results if r is not None], evals_delta


def cmaes_latent_search(
    decoder: LatentProgramTransformer,
    oracle: OracleClient,
    num_params: int,
    cases: list[dict],
    *,
    init_z: np.ndarray | None = None,
    pop_size: int = 64,
    max_iters: int = 25,
    init_sigma: float = 0.75,
    seed: int = 0,
    hindsight_sink: set[tuple[int, tuple[int, ...]]] | None = None,
) -> SearchResult:
    """Separable CMA-ES (`sep-CMA-ES` with CSA + weighted rank-mu diagonal covariance)."""
    rng = np.random.default_rng(seed)
    dim = EMBEDDING_DIM
    mean = (
        init_z.astype(np.float32).copy()
        if init_z is not None
        else np.zeros((dim,), dtype=np.float32)
    )
    mu_eff_k = max(2, pop_size // 4)
    raw_w = np.log(mu_eff_k + 0.5) - np.log(np.arange(1, mu_eff_k + 1, dtype=np.float32))
    weights = raw_w / raw_w.sum()
    mu_eff = float(1.0 / np.sum(weights * weights))

    c_sigma = (mu_eff + 2.0) / (dim + mu_eff + 5.0)
    d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (dim + 1.0)) - 1.0) + c_sigma
    c_c = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
    c_cov = (2.0 + mu_eff) / (dim * dim) * 6.0  # boosted for separable diagonal diag(C)
    chi_n = math.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))

    sigma = float(init_sigma)
    diag_c = np.ones((dim,), dtype=np.float32)
    p_sigma = np.zeros((dim,), dtype=np.float32)
    p_c = np.zeros((dim,), dtype=np.float32)

    best_score = (-1.0, -1e9, -1e6)
    best_tokens: list[int] = []
    best_z = mean.copy()
    best_ex_rate = 0.0
    total_evals = 0
    seen_programs: dict[tuple[int, ...], dict] = {}

    for it in range(1, max_iters + 1):
        sqrt_c = np.sqrt(diag_c)
        z_noise = rng.normal(0.0, 1.0, size=(pop_size - 1, dim)).astype(np.float32)
        pop = np.vstack([mean[None, :], mean[None, :] + sigma * (z_noise * sqrt_c[None, :])])
        pop = np.clip(pop, -4.0, 4.0)

        decoded, results, delta = _eval_pop_cached(
            decoder, oracle, num_params, cases, pop, seen_programs, hindsight_sink
        )
        total_evals += delta

        scored: list[tuple[tuple[float, float, float], int]] = []
        for idx, res in enumerate(results):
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
        elite_idx = [idx for _, idx in scored[:mu_eff_k]]
        elite = pop[elite_idx]
        old_mean = mean
        mean = (weights[:, None] * elite).sum(axis=0).astype(np.float32)
        step = (mean - old_mean) / max(sigma, 1e-6)
        inv_sqrt_c = 1.0 / np.maximum(sqrt_c, 1e-4)

        p_sigma = (
            (1.0 - c_sigma) * p_sigma
            + math.sqrt(c_sigma * (2.0 - c_sigma) * mu_eff) * (step * inv_sqrt_c)
        ).astype(np.float32)
        p_c = ((1.0 - c_c) * p_c + math.sqrt(c_c * (2.0 - c_c) * mu_eff) * step).astype(np.float32)

        centered = (elite - old_mean[None, :]) / max(sigma, 1e-6)
        rank_mu = (weights[:, None] * (centered * centered)).sum(axis=0).astype(np.float32)
        diag_c = np.clip(
            (1.0 - c_cov) * diag_c + c_cov * (0.3 * (p_c * p_c) + 0.7 * rank_mu), 0.02, 2.5
        )
        norm_p = float(np.linalg.norm(p_sigma))
        sigma = float(
            np.clip(sigma * math.exp((c_sigma / d_sigma) * (norm_p / chi_n - 1.0)), 0.08, 1.5)
        )

    return SearchResult(
        solved=False,
        execute_rate=best_ex_rate,
        tokens=best_tokens,
        z=best_z.tolist(),
        iterations=max_iters,
        evaluations=total_evals,
    )


def map_elites_latent_search(
    decoder: LatentProgramTransformer,
    oracle: OracleClient,
    num_params: int,
    cases: list[dict],
    *,
    init_z: np.ndarray | None = None,
    pop_size: int = 64,
    max_iters: int = 25,
    seed: int = 0,
    hindsight_sink: set[tuple[int, tuple[int, ...]]] | None = None,
) -> SearchResult:
    """Quality-Diversity MAP-Elites over `(program_length_bin, opcode_diversity_bin)` niches."""
    rng = np.random.default_rng(seed)
    dim = EMBEDDING_DIM
    base_mu = (
        init_z.astype(np.float32).copy()
        if init_z is not None
        else np.zeros((dim,), dtype=np.float32)
    )

    archive: dict[
        tuple[int, int], tuple[tuple[float, float, float], np.ndarray, list[int], float]
    ] = {}
    best_score = (-1.0, -1e9, -1e6)
    best_tokens: list[int] = []
    best_z = base_mu.copy()
    best_ex_rate = 0.0
    total_evals = 0
    seen_programs: dict[tuple[int, ...], dict] = {}

    for it in range(1, max_iters + 1):
        if it == 1 or not archive:
            noise = rng.normal(0.0, 0.85, size=(pop_size - 1, dim)).astype(np.float32)
            pop = np.vstack([base_mu[None, :], base_mu[None, :] + noise])
        else:
            parents = list(archive.values())
            pop_list = []
            for _ in range(pop_size):
                p1 = parents[int(rng.integers(0, len(parents)))][1]
                if len(parents) >= 2 and rng.random() < 0.35:
                    p2 = parents[int(rng.integers(0, len(parents)))][1]
                    alpha = float(rng.uniform(0.25, 0.75))
                    child = alpha * p1 + (1.0 - alpha) * p2
                else:
                    child = p1.copy()
                scale = float(rng.choice([0.2, 0.45, 0.85]))
                child = child + rng.normal(0.0, scale, size=(dim,)).astype(np.float32)
                pop_list.append(child)
            pop = np.stack(pop_list, axis=0)
        pop = np.clip(pop, -4.0, 4.0)

        decoded, results, delta = _eval_pop_cached(
            decoder, oracle, num_params, cases, pop, seen_programs, hindsight_sink
        )
        total_evals += delta

        for idx, res in enumerate(results):
            toks = decoded[idx]
            sc = _score_candidate(res, cases, len(toks))
            ex = float(res.get("execute_rate", 0.0))
            if sc > best_score:
                best_score = sc
                best_tokens = toks
                best_z = pop[idx].copy()
                best_ex_rate = ex

            len_bin = min(4, len(toks) // 4)
            div_bin = min(4, max(0, len(set(toks)) - 2) // 2)
            cell = (len_bin, div_bin)
            if cell not in archive or sc > archive[cell][0]:
                archive[cell] = (sc, pop[idx].copy(), toks, ex)

        if best_ex_rate >= 1.0:
            return SearchResult(
                solved=True,
                execute_rate=1.0,
                tokens=best_tokens,
                z=best_z.tolist(),
                iterations=it,
                evaluations=total_evals,
            )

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
    z = encoder(
        mx.array(f[None, ...]), mx.array(m[None, ...]), mx.array([num_params], dtype=mx.int32)
    )
    mx.eval(z)
    return np.asarray(z[0].tolist(), dtype=np.float32)
