#!/usr/bin/env python3
"""Generate a semantically deduplicated Program IR v2 dataset via ``vectorc serve-oracle``.

Enumerates canonical, structured, and stack-masked random i32 programs across
``num_params in {0, 1, 2}``, evaluates every candidate in-process through
WebAssembly via ``vectorc serve-oracle``, deduplicates by behavioral I/O
fingerprint (keeping the shortest program per behavior), and writes
``mlx/data/dataset_v1.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from oracle_client import OracleClient, repo_root
from vocab import (
    I32_CONST_TABLE,
    NAME_TO_ID,
    RETURN_ID,
    StackMaskState,
    encode_vcir_module,
)

PROBE_INPUTS: dict[int, list[list[int]]] = {
    0: [[]],
    1: [
        [-42],
        [-10],
        [-5],
        [-3],
        [-2],
        [-1],
        [0],
        [1],
        [2],
        [3],
        [4],
        [5],
        [7],
        [8],
        [16],
        [42],
    ],
    2: [
        [1, 2],
        [40, 2],
        [-1, 1],
        [5, 2],
        [2, 5],
        [6, 7],
        [3, -4],
        [0, 99],
        [-2, -5],
        [-5, -2],
        [7, 7],
        [0, 0],
        [10, 3],
        [-3, 1],
        [8, 4],
        [42, 10],
    ],
}

BINOP_IDS = [
    NAME_TO_ID["i32_add"],
    NAME_TO_ID["i32_sub"],
    NAME_TO_ID["i32_mul"],
    NAME_TO_ID["i32_xor"],
    NAME_TO_ID["i32_and"],
    NAME_TO_ID["i32_or"],
    NAME_TO_ID["i32_shl"],
    NAME_TO_ID["i32_shr_s"],
    NAME_TO_ID["i32_eq"],
    NAME_TO_ID["i32_lt_s"],
    NAME_TO_ID["i32_gt_s"],
]
CMP_IDS = [NAME_TO_ID["i32_eq"], NAME_TO_ID["i32_lt_s"], NAME_TO_ID["i32_gt_s"]]
ARITH_IDS = [
    NAME_TO_ID["i32_add"],
    NAME_TO_ID["i32_sub"],
    NAME_TO_ID["i32_mul"],
    NAME_TO_ID["i32_xor"],
    NAME_TO_ID["i32_and"],
    NAME_TO_ID["i32_or"],
]
CONST_IDS = [NAME_TO_ID[f"i32_const_{v}"] for v in I32_CONST_TABLE]
SELECT_ID = NAME_TO_ID["select"]
EQZ_ID = NAME_TO_ID["i32_eqz"]


def _leaves(num_params: int) -> list[int]:
    return [3 + i for i in range(num_params)] + CONST_IDS


def generate_candidates(seed: int = 42, n_random: int = 18_000) -> dict[int, list[list[int]]]:
    rng = random.Random(seed)
    by_params: dict[int, set[tuple[int, ...]]] = {0: set(), 1: set(), 2: set()}

    def add(np_: int, body_no_ret: list[int]) -> None:
        seq = (*body_no_ret, RETURN_ID)
        if len(seq) <= 16:
            by_params[np_].add(seq)

    # 1. Seed canonical benchmarks.
    root = repo_root()
    for p in sorted((root / "benchmarks" / "programs").glob("*.vcir")):
        mod = json.loads(p.read_text(encoding="utf-8"))
        if any(t != "i32" for t in mod["func"]["sig"]["params"]) or mod["func"]["sig"][
            "results"
        ] != ["i32"]:
            continue
        np_ = len(mod["func"]["sig"]["params"])
        if np_ in by_params:
            by_params[np_].add(tuple(encode_vcir_module(mod)))

    # 2. 0-param: constants and simple constant expressions.
    for c in CONST_IDS:
        add(0, [c])
        add(0, [c, EQZ_ID])
    for c1 in CONST_IDS:
        for c2 in CONST_IDS:
            for op in ARITH_IDS:
                add(0, [c1, c2, op])

    # 3. Systematic 1-param and 2-param templates.
    for np_ in (1, 2):
        leaves = _leaves(np_)
        params = [3 + i for i in range(np_)]
        # Depth 0 & unary
        for a in leaves:
            add(np_, [a])
            add(np_, [a, EQZ_ID])
        # Depth 1: a op b
        for a in leaves:
            for b in leaves:
                for op in BINOP_IDS:
                    add(np_, [a, b, op])
                    add(np_, [a, b, op, EQZ_ID])
        # Depth 2 with at least one param: (p op1 x) op2 y and x op2 (p op1 y)
        for p in params:
            for x in leaves:
                for op1 in ARITH_IDS + CMP_IDS:
                    for y in leaves:
                        for op2 in ARITH_IDS + CMP_IDS:
                            if np_ == 1 or (x in params or y in params or rng.random() < 0.25):
                                add(np_, [p, x, op1, y, op2])
                                add(np_, [y, p, x, op1, op2])
        # Branchless select templates: select(v1, v2, cmp(a, b))
        for _ in range(2_500):
            v1 = (
                [rng.choice(params), rng.choice(leaves), rng.choice(ARITH_IDS)]
                if rng.random() < 0.35
                else [rng.choice(leaves)]
            )
            v2 = (
                [rng.choice(params), rng.choice(leaves), rng.choice(ARITH_IDS)]
                if rng.random() < 0.35
                else [rng.choice(leaves)]
            )
            c_left = rng.choice(params)
            c_right = rng.choice(leaves)
            cond = [c_left, c_right, rng.choice(CMP_IDS)]
            if rng.random() < 0.25:
                cond.append(EQZ_ID)
            add(np_, [*v1, *v2, *cond, SELECT_ID])

        # Structured 2-expr combinations: (e1) op (e2)
        for _ in range(2_500):
            e1 = [rng.choice(params), rng.choice(leaves), rng.choice(ARITH_IDS)]
            e2 = [rng.choice(params), rng.choice(leaves), rng.choice(ARITH_IDS)]
            add(np_, [*e1, *e2, rng.choice(ARITH_IDS + CMP_IDS)])

    # 4. Random stack-masked rollouts (short/clean programs len 3..9).
    useful_weights = {i: 1.0 for i in range(3, 31)}
    useful_weights[NAME_TO_ID["drop"]] = 0.02
    for i in range(3, 7):
        useful_weights[i] = 3.5
    for i in (NAME_TO_ID["i32_add"], NAME_TO_ID["i32_sub"], NAME_TO_ID["i32_mul"], SELECT_ID):
        useful_weights[i] = 2.5

    for _ in range(n_random):
        np_ = rng.choice([1, 2, 2])
        max_len = rng.randint(3, 9)
        st = StackMaskState(np_, max_len)
        seq: list[int] = []
        while not st.is_finished():
            mask = st.valid_mask()
            choices = [i for i, ok in enumerate(mask) if ok]
            # Avoid premature return before length 3 unless forced.
            if len(choices) > 1 and RETURN_ID in choices and len(seq) < 3:
                choices.remove(RETURN_ID)
            weights = [useful_weights.get(c, 1.0) for c in choices]
            pick = rng.choices(choices, weights=weights, k=1)[0]
            seq.append(pick)
            st.step(pick)
        by_params[np_].add(tuple(seq))

    return {np_: [list(s) for s in sorted(seqs)] for np_, seqs in by_params.items()}


def split_for_behavior(num_params: int, outputs: tuple[int, ...]) -> str:
    key = f"{num_params}:{','.join(map(str, outputs))}".encode()
    h = int(hashlib.sha256(key).hexdigest()[:8], 16) % 20
    if h < 17:
        return "train"  # 85%
    if h == 17:
        return "val"  # 5%
    return "test"  # 10%


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "data" / "dataset_v1.json"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-rollouts", type=int, default=4_500)
    parser.add_argument(
        "--canonicalize",
        action="store_true",
        help="Canonicalize every program via Rust egg e-graphs.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cands = generate_candidates(seed=args.seed, n_random=args.random_rollouts)
    total_cands = sum(len(v) for v in cands.values())
    print(
        f"Generated {total_cands} unique syntactic candidates across 0/1/2 params in {time.perf_counter() - t0:.2f}s"
    )

    # Behavioral deduplication: keep shortest token sequence per (num_params, outputs).
    best_by_behavior: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    batch_size = 512

    canon_stats = {"enabled": bool(args.canonicalize), "compressed_programs": 0, "tokens_saved": 0}
    with OracleClient() as oracle:
        for np_, seqs in cands.items():
            inputs = PROBE_INPUTS[np_]
            for start in range(0, len(seqs), batch_size):
                chunk = seqs[start : start + batch_size]
                items = [
                    {"num_params": np_, "tokens": seq, "inputs": inputs, "fuel": 50_000}
                    for seq in chunk
                ]
                results = oracle.eval_tokens_batch(items)
                for seq, res in zip(chunk, results):
                    if not res.get("ok"):
                        continue
                    outs = tuple(int(v) for v in res["outputs"])
                    key = (np_, outs)
                    prev = best_by_behavior.get(key)
                    if (
                        prev is None
                        or len(seq) < len(prev)
                        or (len(seq) == len(prev) and seq < prev)
                    ):
                        best_by_behavior[key] = seq

        if args.canonicalize and best_by_behavior:
            keys = list(best_by_behavior.keys())
            for start in range(0, len(keys), batch_size):
                sub_keys = keys[start : start + batch_size]
                canon_req = [{"num_params": k[0], "tokens": best_by_behavior[k]} for k in sub_keys]
                canon_res = oracle.canonicalize_tokens_batch(canon_req)
                for k, cres in zip(sub_keys, canon_res):
                    if not cres.get("ok"):
                        continue
                    opt_toks = [int(t) for t in cres["tokens"]]
                    old_toks = best_by_behavior[k]
                    if len(opt_toks) <= len(old_toks) and opt_toks != old_toks:
                        canon_stats["compressed_programs"] += 1
                        canon_stats["tokens_saved"] += max(0, len(old_toks) - len(opt_toks))
                        best_by_behavior[k] = opt_toks

    rows = []
    split_counts = {"train": 0, "val": 0, "test": 0}
    param_counts = {0: 0, 1: 0, 2: 0}
    for (np_, outs), tokens in sorted(
        best_by_behavior.items(), key=lambda kv: (kv[0][0], len(kv[1]), kv[1])
    ):
        split = split_for_behavior(np_, outs)
        split_counts[split] += 1
        param_counts[np_] += 1
        rows.append(
            {
                "num_params": np_,
                "tokens": tokens,
                "outputs": list(outs),
                "split": split,
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2 if args.canonicalize else 1,
        "probe_inputs": {str(k): v for k, v in PROBE_INPUTS.items()},
        "canonicalization": canon_stats,
        "counts": {
            "total": len(rows),
            "splits": split_counts,
            "by_params": {str(k): v for k, v in param_counts.items()},
        },
        "rows": rows,
    }
    args.out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    dt = time.perf_counter() - t0
    print(f"Wrote {len(rows)} unique behavioral programs to {args.out} in {dt:.2f}s")
    print(f"Splits: {split_counts} | By params: {param_counts}")


if __name__ == "__main__":
    main()
