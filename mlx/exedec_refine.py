#!/usr/bin/env python3
"""ExeDec Execution-Trace Subgoal Decomposition & Iterative Refinement (Workstream 5c).

Combines:
1. Trained `SpecEncoderV2` + `LatentProgramTransformer` (`decoder_v1.safetensors`)
2. Exact stack execution traces (`eval_trace` in `vectorc serve-oracle`)
3. Execution-trace residual subgoal decomposition + `egg` canonicalization + Z3 formal proof.

Demonstrates how observing intermediate execution states lets the agent decompose composite
multi-step programs (including 2x compositional depth tasks beyond direct 1-shot decoding depth).
"""

from __future__ import annotations

import json
import time
from typing import Any

import mlx.core as mx
from exedec_model import ExeDecPolicy, load_exedec_safetensors
from hybrid_search import hybrid_latent_search
from latent_search import encode_initial_z
from model import load_decoder_safetensors, load_encoder_safetensors, load_surrogate_safetensors
from oracle_client import OracleClient, repo_root
from vocab import NAME_TO_ID, RETURN_ID, decode_tokens_to_names


def _build_ir_module(
    num_params: int, body: list[dict[str, Any]], name: str = "run"
) -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": name,
        "func": {
            "sig": {"params": ["i32"] * num_params, "results": ["i32"]},
            "locals": [],
            "body": body,
        },
    }


def _strip_return(mod: dict[str, Any]) -> list[dict[str, Any]]:
    body = list(mod["func"]["body"])
    if body and body[-1].get("op") == "return":
        body = body[:-1]
    return body


def _op_token(name: str) -> int:
    return NAME_TO_ID[name]


EXEDEC_COMPOSITE_TASKS: list[dict[str, Any]] = [
    {
        "id": "exedec_01_sum_xor_mask",
        "description": "((p0 ^ p1) + (p0 & p1)) * p2 -> composite 2x depth",
        "num_params": 3,
        "inputs": [
            [-3, 5, 2],
            [7, 1, -2],
            [2, 6, 3],
            [0, 9, -1],
            [12, 10, 5],
            [4, 4, 3],
            [-1, -1, 4],
            [8, 3, -3],
        ],
        "spec_body": [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_xor"},
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_and"},
            {"op": "i32_add"},
            {"op": "local_get", "index": 2},
            {"op": "i32_mul"},
            {"op": "return"},
        ],
    },
    {
        "id": "exedec_02_abs_diff_add",
        "description": "abs(p0 - p1) + p2 -> composite branching + arithmetic",
        "num_params": 3,
        "inputs": [
            [10, 3, 5],
            [3, 10, 5],
            [-4, 2, 1],
            [8, 8, -3],
            [16, 4, 2],
            [0, 7, 9],
            [-5, -1, 3],
            [1, 9, -2],
        ],
        "spec_body": [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_gt_s"},
            {
                "op": "if_else",
                "result": "i32",
                "then_body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_sub"},
                ],
                "else_body": [
                    {"op": "local_get", "index": 1},
                    {"op": "local_get", "index": 0},
                    {"op": "i32_sub"},
                ],
            },
            {"op": "local_get", "index": 2},
            {"op": "i32_add"},
            {"op": "return"},
        ],
    },
    {
        "id": "exedec_03_shift_xor_mask4",
        "description": "((p0 << 2) ^ p1) + (p0 & 3)",
        "num_params": 2,
        "inputs": [[3, 5], [9, -1], [0, 7], [-6, 12], [15, 3], [4, 1], [-2, -3], [10, 8]],
        "spec_body": [
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 2},
            {"op": "i32_shl"},
            {"op": "local_get", "index": 1},
            {"op": "i32_xor"},
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 3},
            {"op": "i32_and"},
            {"op": "i32_add"},
            {"op": "return"},
        ],
    },
    {
        "id": "exedec_04_bilinear_mix",
        "description": "((p0 + 1) * (p1 - 1)) ^ (p0 + p1)",
        "num_params": 2,
        "inputs": [[2, 5], [7, 3], [0, 0], [-3, 4], [10, -2], [6, 6], [-1, 8], [4, -5]],
        "spec_body": [
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 1},
            {"op": "i32_add"},
            {"op": "local_get", "index": 1},
            {"op": "i32_const", "value": 1},
            {"op": "i32_sub"},
            {"op": "i32_mul"},
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_add"},
            {"op": "i32_xor"},
            {"op": "return"},
        ],
    },
    {
        "id": "exedec_05_select_scaled",
        "description": "(select(p0 + p1, p0 - p1, p2 > 0) << 1) - 1",
        "num_params": 3,
        "inputs": [
            [5, 3, 1],
            [5, 3, 0],
            [-2, 6, 4],
            [9, 1, -1],
            [0, 4, 2],
            [7, 2, -5],
            [-4, -2, 3],
            [3, 8, -2],
        ],
        "spec_body": [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_add"},
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_sub"},
            {"op": "local_get", "index": 2},
            {"op": "i32_const", "value": 0},
            {"op": "i32_gt_s"},
            {"op": "select"},
            {"op": "i32_const", "value": 1},
            {"op": "i32_shl"},
            {"op": "i32_const", "value": 1},
            {"op": "i32_sub"},
            {"op": "return"},
        ],
    },
    {
        "id": "exedec_06_poly_chain",
        "description": "((p0 * p0) + p0) + ((p1 * p1) - p1)",
        "num_params": 2,
        "inputs": [[2, 3], [4, 5], [0, 1], [-3, 2], [5, -2], [1, 0], [-1, 4], [6, -3]],
        "spec_body": [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 0},
            {"op": "i32_mul"},
            {"op": "local_get", "index": 0},
            {"op": "i32_add"},
            {"op": "local_get", "index": 1},
            {"op": "local_get", "index": 1},
            {"op": "i32_mul"},
            {"op": "local_get", "index": 1},
            {"op": "i32_sub"},
            {"op": "i32_add"},
            {"op": "return"},
        ],
    },
]


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def _inv_div_exact(y: int, s: int) -> int | None:
    if s == 0:
        return 0 if y == 0 else None
    q, rem = divmod(abs(y), abs(s))
    if rem != 0:
        return None
    return _i32(-q if (y < 0) ^ (s < 0) else q)


def _propose_direct_neural(
    policy: ExeDecPolicy | None,
    oracle: OracleClient,
    np_: int,
    inputs: list[list[int]],
    vals: list[int],
    cases: list[dict[str, Any]],
    *,
    num_samples: int = 96,
    seed: int = 0,
) -> list[int] | None:
    if policy is None:
        return None
    seqs = policy.propose_sequences(
        np_,
        inputs,
        vals,
        s1_vals=None,
        num_samples=num_samples,
        temperature=0.75,
        seed=seed,
    )
    if not seqs:
        return None
    evals = oracle.eval_tokens_batch(
        [{"num_params": np_, "tokens": s, "cases": cases} for s in seqs]
    )
    for seq, ev in zip(seqs, evals):
        if float(ev.get("execute_rate", 0.0)) >= 1.0:
            return seq
    return None


def _propose_neural_continuation(
    policy: ExeDecPolicy | None,
    oracle: OracleClient,
    np_: int,
    inputs: list[list[int]],
    vals: list[int],
    s1_toks: list[int],
    s1_outs: list[int],
    cases: list[dict[str, Any]],
    *,
    num_samples: int = 128,
    seed: int = 0,
) -> list[int] | None:
    if policy is None:
        return None
    suffixes = policy.propose_sequences(
        np_,
        inputs,
        vals,
        s1_vals=s1_outs,
        num_samples=num_samples,
        temperature=0.8,
        seed=seed,
    )
    if not suffixes:
        return None
    s1_prefix = [t for t in s1_toks if t != RETURN_ID]
    candidates = [[*s1_prefix, *suf] for suf in suffixes]
    evals = oracle.eval_tokens_batch(
        [{"num_params": np_, "tokens": c, "cases": cases} for c in candidates]
    )
    for cand, ev in zip(candidates, evals):
        if float(ev.get("execute_rate", 0.0)) >= 1.0:
            canon = oracle.canonicalize_tokens_batch([{"num_params": np_, "tokens": cand}])[0]
            return canon["tokens"] if canon.get("ok") else cand
    return None


def _solve_subgoal(
    encoder,
    decoder,
    surrogate,
    oracle: OracleClient,
    np_: int,
    inputs: list[list[int]],
    vals: list[int],
    checkpoints: list[list[int]],
    depth: int,
    seed_base: int = 0,
    exedec_policy: ExeDecPolicy | None = None,
) -> tuple[list[int] | None, str]:
    """Recursively synthesize IR tokens computing `vals` using neural ExeDec + trace checkpoints."""
    cases = [{"args": a, "expect_i32": int(v)} for a, v in zip(inputs, vals)]
    # 1. Direct neural ExeDec policy proposal + hybrid latent search
    direct_n = _propose_direct_neural(
        exedec_policy, oracle, np_, inputs, vals, cases, num_samples=96, seed=seed_base + 7
    )
    if direct_n is not None:
        return direct_n, "exedec_neural_direct"

    hyb = hybrid_latent_search(
        encoder,
        decoder,
        surrogate,
        oracle,
        np_,
        cases,
        grad_steps=20,
        smc_particles=32,
        cem_max_iters=14,
        cem_pop_size=48,
        seed=seed_base + 1,
    )
    if hyb.execute_rate >= 1.0:
        return hyb.tokens, "hybrid_direct"
    if depth <= 1:
        return None, "unsolved"

    # 2. Trace-guided decomposition: solve intermediate execution checkpoints (direct neural + hybrid),
    #    and iteratively chain neural depth-1 continuations cp_a -> cp_b -> ... -> final!
    solved_subs: list[tuple[list[int], list[int]]] = []
    seen_s1_outs: set[tuple[int, ...]] = set()
    for c_idx, cp in enumerate(checkpoints):
        if cp == vals:
            continue
        cp_key = tuple(cp)
        if cp_key in seen_s1_outs:
            continue
        cp_cases = [{"args": a, "expect_i32": int(m)} for a, m in zip(inputs, cp)]
        s1_cand = _propose_direct_neural(
            exedec_policy,
            oracle,
            np_,
            inputs,
            cp,
            cp_cases,
            num_samples=64,
            seed=seed_base + 50 + c_idx,
        )
        if s1_cand is None:
            sub_res = hybrid_latent_search(
                encoder,
                decoder,
                surrogate,
                oracle,
                np_,
                cp_cases,
                grad_steps=16,
                smc_particles=24,
                cem_max_iters=10,
                cem_pop_size=40,
                seed=seed_base + 100 + c_idx,
            )
            if sub_res.execute_rate >= 1.0:
                s1_cand = sub_res.tokens
        if s1_cand is not None:
            ev = oracle.eval_tokens_batch(
                [{"num_params": np_, "tokens": s1_cand, "inputs": inputs}]
            )[0]
            outs = ev.get("outputs")
            if outs and len(outs) == len(inputs):
                outs_i = [int(x) for x in outs]
                seen_s1_outs.add(tuple(outs_i))
                solved_subs.append((s1_cand, outs_i))

    # 2b. Check 2-hop trace progression via neural depth-1 continuation onto remaining checkpoints
    if exedec_policy is not None and solved_subs:
        extra_subs: list[tuple[list[int], list[int]]] = []
        for s_idx, (s1_toks, s1_outs) in enumerate(list(solved_subs)[:4]):
            for c_idx, cp in enumerate(checkpoints):
                cp_key = tuple(cp)
                if cp == vals or cp_key in seen_s1_outs:
                    continue
                cp_cases = [{"args": a, "expect_i32": int(m)} for a, m in zip(inputs, cp)]
                chained = _propose_neural_continuation(
                    exedec_policy,
                    oracle,
                    np_,
                    inputs,
                    cp,
                    s1_toks,
                    s1_outs,
                    cp_cases,
                    num_samples=96,
                    seed=seed_base + 300 + s_idx * 31 + c_idx,
                )
                if chained is not None:
                    seen_s1_outs.add(cp_key)
                    extra_subs.append((chained, list(cp)))
        solved_subs.extend(extra_subs)

    # 3. Neural depth-1 continuation directly from each solved intermediate trace to target `vals`
    for s_idx, (s1_toks, s1_outs) in enumerate(solved_subs):
        for attempt in range(2):
            neural_cand = _propose_neural_continuation(
                exedec_policy,
                oracle,
                np_,
                inputs,
                vals,
                s1_toks,
                s1_outs,
                cases,
                num_samples=160,
                seed=seed_base + 700 + s_idx * 23 + attempt * 97,
            )
            if neural_cand is not None:
                return neural_cand, "exedec_neural_continuation"

    # 4. Conditional Branch Partitioning (`select(then_expr, else_expr, cond)` using binary `{0, 1}` checkpoints)
    for s_idx, (cond_toks, cond_outs) in enumerate(solved_subs):
        if not cond_outs or not all(v in (0, 1) for v in cond_outs):
            continue
        pos_in = [x for x, c in zip(inputs, cond_outs) if c != 0]
        pos_y = [y for y, c in zip(vals, cond_outs) if c != 0]
        neg_in = [x for x, c in zip(inputs, cond_outs) if c == 0]
        neg_y = [y for y, c in zip(vals, cond_outs) if c == 0]
        if not pos_in or not neg_in:
            continue
        t_toks, _ = _solve_subgoal(
            encoder,
            decoder,
            surrogate,
            oracle,
            np_,
            pos_in,
            pos_y,
            [],
            depth=1,
            seed_base=seed_base + 1100 + s_idx * 29,
            exedec_policy=exedec_policy,
        )
        if t_toks is None:
            continue
        f_toks, _ = _solve_subgoal(
            encoder,
            decoder,
            surrogate,
            oracle,
            np_,
            neg_in,
            neg_y,
            [],
            depth=1,
            seed_base=seed_base + 1300 + s_idx * 31,
            exedec_policy=exedec_policy,
        )
        if f_toks is None:
            continue
        composed = (
            [t for t in t_toks if t != RETURN_ID]
            + [t for t in f_toks if t != RETURN_ID]
            + [t for t in cond_toks if t != RETURN_ID]
            + [_op_token("select"), RETURN_ID]
        )
        canon = oracle.canonicalize_tokens_batch([{"num_params": np_, "tokens": composed}])[0]
        final_toks = canon["tokens"] if canon.get("ok") else composed
        ev_final = oracle.eval_tokens_batch(
            [{"num_params": np_, "tokens": final_toks, "cases": cases}]
        )[0]
        if float(ev_final.get("execute_rate", 0.0)) >= 1.0:
            return final_toks, "exedec_branch_select"

    # 5. Fallback inverse-op residual decomposition
    bin_ops: list[tuple[str, Any]] = [
        ("i32_add", lambda y, s: _i32(y - s)),
        ("i32_sub", lambda y, s: _i32(s - y)),
        ("i32_xor", lambda y, s: _i32(y ^ s)),
        ("i32_mul", _inv_div_exact),
    ]
    for s_idx, (s1_toks, s1_outs) in enumerate(solved_subs[:4]):
        for op_name, inv_fn in bin_ops:
            res_list: list[int] = []
            valid = True
            for y, s in zip(vals, s1_outs):
                rv = inv_fn(y, s)
                if rv is None:
                    valid = False
                    break
                res_list.append(int(rv))
            if not valid:
                continue
            s2_toks, _ = _solve_subgoal(
                encoder,
                decoder,
                surrogate,
                oracle,
                np_,
                inputs,
                res_list,
                checkpoints,
                depth=depth - 1,
                seed_base=seed_base + 500 + s_idx * 17,
                exedec_policy=exedec_policy,
            )
            if s2_toks is None:
                continue
            composed = (
                [t for t in s1_toks if t != RETURN_ID]
                + [t for t in s2_toks if t != RETURN_ID]
                + [_op_token(op_name), RETURN_ID]
            )
            canon = oracle.canonicalize_tokens_batch([{"num_params": np_, "tokens": composed}])[0]
            final_toks = canon["tokens"] if canon.get("ok") else composed
            ev_final = oracle.eval_tokens_batch(
                [{"num_params": np_, "tokens": final_toks, "cases": cases}]
            )[0]
            if float(ev_final.get("execute_rate", 0.0)) >= 1.0:
                return final_toks, "exedec_trace_cegis"
    return None, "unsolved"


def solve_with_exedec(
    task: dict[str, Any],
    encoder,
    decoder,
    surrogate,
    oracle: OracleClient,
    exedec_policy: ExeDecPolicy | None = None,
) -> dict[str, Any]:
    """Solve a composite multi-step task using `eval_trace` residual decomposition + Z3 CEGIS."""
    np_ = int(task["num_params"])
    inputs = list(task["inputs"])
    spec_mod = _build_ir_module(np_, task["spec_body"])
    spec_ev = oracle.eval_ir(spec_mod, inputs=inputs)
    targets = [int(v) for v in spec_ev["outputs"]]
    cases = [{"args": a, "expect_i32": y} for a, y in zip(inputs, targets)]

    # 1. Baseline 1-shot latent decode (without trace decomposition)
    z0 = encode_initial_z(encoder, np_, cases)
    z0_mx = mx.array(z0[None, :])
    greedy_toks = decoder.decode_batch_masked(z0_mx, np_, temperature=0.0)[0]
    g_res = oracle.eval_tokens_batch([{"num_params": np_, "tokens": greedy_toks, "cases": cases}])[
        0
    ]
    if float(g_res["execute_rate"]) >= 1.0:
        eq = oracle.check_equiv(np_, greedy_toks, spec_mod, solver="auto")
        if eq.get("equivalent"):
            return {
                "id": task["id"],
                "greedy_solved": True,
                "exedec_solved": True,
                "strategy": "greedy_direct",
                "subgoals_used": 1,
                "formal_equivalent": True,
            }

    # 2. Extract stack_depth==1 intermediate execution checkpoints from `eval_trace`
    checkpoints: list[list[int]] = []
    try:
        trace_resp = oracle.eval_trace(spec_mod, inputs)
    except RuntimeError:
        trace_resp = None

    # Filter checkpoints to non-trivial computed intermediates (exclude raw inputs p_i and constants)
    param_cols = [[int(row[k]) for row in inputs] for k in range(np_)]
    if trace_resp and trace_resp.get("traces"):
        n_steps = len(trace_resp["traces"][0])
        seen_cp: set[tuple[int, ...]] = set()
        for step_idx in range(n_steps - 1):
            vals = []
            ok = True
            depth_one = True
            for tr in trace_resp["traces"]:
                if step_idx >= len(tr) or tr[step_idx].get("stack_top") is None:
                    ok = False
                    break
                if tr[step_idx].get("stack_depth") != 1:
                    depth_one = False
                vals.append(int(tr[step_idx]["stack_top"]))
            t_key = tuple(vals)
            if (
                ok
                and len(set(vals)) > 1
                and vals != targets
                and vals not in param_cols
                and t_key not in seen_cp
            ):
                seen_cp.add(t_key)
                if depth_one:
                    checkpoints.insert(0, vals)
                else:
                    checkpoints.append(vals)

    # Also add branchless condition subgoals if spec uses IfElse/Select
    # With CEGIS loop (up to 3 Z3 counterexample augmentations if a synthesized candidate isn't globally equivalent)
    cur_inputs = list(inputs)
    cur_targets = list(targets)
    cur_checkpoints = list(checkpoints)
    for cegis_round in range(3):
        cand_toks, strategy = _solve_subgoal(
            encoder,
            decoder,
            surrogate,
            oracle,
            np_,
            cur_inputs,
            cur_targets,
            cur_checkpoints,
            depth=2,
            seed_base=cegis_round * 1000,
            exedec_policy=exedec_policy,
        )
        if cand_toks is None:
            break
        eq = oracle.check_equiv(np_, cand_toks, spec_mod, solver="auto")
        if eq.get("equivalent"):
            return {
                "id": task["id"],
                "greedy_solved": False,
                "exedec_solved": True,
                "strategy": strategy,
                "subgoals_used": 2 if cur_checkpoints else 1,
                "cegis_rounds": cegis_round + 1,
                "composed_len": len(cand_toks),
                "formal_equivalent": True,
                "decoded_names": decode_tokens_to_names(cand_toks),
            }
        cx = eq.get("counterexample")
        if not cx or not cx.get("args"):
            break
        cx_args = [int(a) for a in cx["args"]]
        cur_inputs.append(cx_args)
        cur_targets.append(int(cx["expect_i32"]))
        if trace_resp is not None:
            try:
                tr_new = oracle.eval_trace(spec_mod, cur_inputs)
                # Rebuild checkpoints for augmented inputs
                new_cps = []
                n_steps = len(tr_new["traces"][0])
                for step_idx in range(n_steps - 1):
                    vals = [
                        int(row[step_idx]["stack_top"])
                        for row in tr_new["traces"]
                        if row[step_idx].get("stack_top") is not None
                    ]
                    if len(vals) == len(cur_inputs) and len(set(vals)) > 1 and vals != cur_targets:
                        new_cps.append(vals)
                cur_checkpoints = new_cps
            except RuntimeError:
                pass

    return {
        "id": task["id"],
        "greedy_solved": False,
        "exedec_solved": False,
        "strategy": "unsolved",
        "subgoals_used": 0,
        "formal_equivalent": False,
    }


def run_benchmark() -> dict[str, Any]:
    root = repo_root()
    encoder = load_encoder_safetensors(str(root / "models" / "spec_encoder_v1.safetensors"))
    decoder = load_decoder_safetensors(str(root / "models" / "decoder_v1.safetensors"))
    surrogate = load_surrogate_safetensors(str(root / "models" / "neural_executor_v1.safetensors"))
    exedec_path = root / "models" / "exedec_v1.safetensors"
    exedec_policy = load_exedec_safetensors(str(exedec_path)) if exedec_path.is_file() else None

    t0 = time.perf_counter()
    task_reports = []
    with OracleClient() as oracle:
        for task in EXEDEC_COMPOSITE_TASKS:
            task_reports.append(
                solve_with_exedec(
                    task,
                    encoder,
                    decoder,
                    surrogate,
                    oracle,
                    exedec_policy=exedec_policy,
                )
            )

    greedy_n = sum(1 for r in task_reports if r["greedy_solved"])
    exedec_n = sum(1 for r in task_reports if r["exedec_solved"])
    return {
        "total_tasks": len(task_reports),
        "greedy_direct_solved": greedy_n,
        "exedec_solved": exedec_n,
        "tasks": task_reports,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    rep = run_benchmark()
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
