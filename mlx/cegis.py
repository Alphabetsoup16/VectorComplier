"""Neural CEGIS + Rust egg E-Graph Superoptimization loop over MLX + vc-smt."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from latent_search import cem_latent_search, encode_initial_z
from model import LatentProgramTransformer, SpecEncoder
from oracle_client import OracleClient


@dataclass
class CegisResult:
    solved: bool
    equivalent: bool
    proven_formal: bool
    solver: str
    rounds: int
    evaluations: int
    counterexamples: list[dict[str, Any]]
    tokens: list[int]
    canonical_tokens: list[int]
    z: list[float]


def neural_cegis(
    encoder: SpecEncoder,
    decoder: LatentProgramTransformer,
    oracle: OracleClient,
    spec_module: dict[str, Any],
    public_cases: list[dict[str, Any]],
    *,
    max_rounds: int = 6,
    pop_size: int = 80,
    elite_k: int = 10,
    max_iters: int = 25,
    solver: str = "auto",
    seed: int = 0,
    hindsight_sink: set[tuple[int, tuple[int, ...]]] | None = None,
) -> CegisResult:
    """Counterexample-Guided Inductive Synthesis in latent space.

    1. Optimize z in R^256 on active_cases via CEM.
    2. Canonicalize candidate tokens via Rust `egg` e-graphs.
    3. Verify full 2^(32*k) equivalence via `vc-smt` (Z3 / Bitwuzla / Fuzz).
    4. If a counterexample is returned, append it to active_cases and loop.
    """
    num_params = len(spec_module["func"]["sig"]["params"])
    active_cases = [dict(c) for c in public_cases]
    seen_args = {tuple(int(x) for x in c["args"]) for c in active_cases}
    counterexamples: list[dict[str, Any]] = []
    total_evals = 0

    best_tokens: list[int] = []
    best_canon: list[int] = []
    best_z: list[float] = []
    z_public = encode_initial_z(encoder, num_params, public_cases)

    for rnd in range(1, max_rounds + 1):
        if rnd == 1:
            z0 = z_public
            sigma = 0.85
        else:
            import numpy as np

            # Avoid OOD SpecEncoder jumps on large 32-bit Z3 counterexamples by blending
            # the public spec prior with the previous round's near-miss latent vector.
            prev_z = np.asarray(best_z, dtype=np.float32)
            z0 = 0.5 * prev_z + 0.5 * z_public
            sigma = 0.95
        sr = cem_latent_search(
            decoder,
            oracle,
            num_params,
            active_cases,
            init_z=z0,
            pop_size=pop_size,
            elite_k=elite_k,
            max_iters=max_iters,
            init_sigma=sigma,
            seed=seed + rnd * 31,
            hindsight_sink=hindsight_sink,
        )
        total_evals += sr.evaluations
        best_tokens = list(sr.tokens)
        best_z = list(sr.z)

        if not sr.solved:
            canon_res = oracle.canonicalize_tokens_batch(
                [{"num_params": num_params, "tokens": best_tokens}]
            )[0]
            best_canon = canon_res.get("tokens", best_tokens)
            return CegisResult(
                solved=False,
                equivalent=False,
                proven_formal=False,
                solver=solver,
                rounds=rnd,
                evaluations=total_evals,
                counterexamples=counterexamples,
                tokens=best_tokens,
                canonical_tokens=best_canon,
                z=best_z,
            )

        canon_res = oracle.canonicalize_tokens_batch(
            [{"num_params": num_params, "tokens": best_tokens}]
        )[0]
        best_canon = [int(t) for t in canon_res.get("tokens", best_tokens)]

        eq = oracle.check_equiv(num_params, best_canon, spec_module, solver=solver)
        if eq.get("equivalent", False):
            return CegisResult(
                solved=True,
                equivalent=True,
                proven_formal=bool(eq.get("proven_formal", False)),
                solver=str(eq.get("solver", solver)),
                rounds=rnd,
                evaluations=total_evals,
                counterexamples=counterexamples,
                tokens=best_tokens,
                canonical_tokens=best_canon,
                z=best_z,
            )

        cx = eq.get("counterexample")
        if not cx:
            break
        arg_key = tuple(int(x) for x in cx["args"])
        if arg_key in seen_args:
            break
        seen_args.add(arg_key)
        cx_case = {"args": list(arg_key), "expect_i32": int(cx["expect_i32"])}
        counterexamples.append(
            {
                "args": list(arg_key),
                "expect_i32": int(cx["expect_i32"]),
                "got_i32": int(cx["got_i32"]),
            }
        )
        active_cases.append(cx_case)

    return CegisResult(
        solved=False,
        equivalent=False,
        proven_formal=False,
        solver=solver,
        rounds=max_rounds,
        evaluations=total_evals,
        counterexamples=counterexamples,
        tokens=best_tokens,
        canonical_tokens=best_canon,
        z=best_z,
    )
