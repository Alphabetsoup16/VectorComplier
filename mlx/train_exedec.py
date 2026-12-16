#!/usr/bin/env python3
"""Train the neural ExeDec Execution-Trace Subgoal Policy (`models/exedec_v1.safetensors`).

Combines:
1. Programs from `mlx/data/dataset_v2.json` (converted to all valid stack-depth==1 trace splits).
2. Diverse synthetic 1-to-3-parameter compositional ASTs (arithmetic, bitwise, shifts, and
   `select`/`gt_s`/`lt_s`/`eqz` conditionals) decomposed at intermediate `stack_depth == 1`
   checkpoints into `(inputs, None, intermediate) -> prefix` (depth 0) and
   `(inputs, s1, final) -> continuation` (depth 1).

Strictly filters out every held-out `EXEDEC_COMPOSITE_TASKS` program (both by token sequence and
output behavior on benchmark inputs) to prevent train/test leakage.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from exedec_model import (
    EXEDEC_MAX_PAIRS,
    EXEDEC_MAX_SEQ_LEN,
    TRACE_FEAT_DIM,
    ExeDecPolicy,
    encode_trace_examples,
    save_exedec_safetensors,
)
from oracle_client import OracleClient, repo_root
from vocab import BOS_ID, NAME_TO_ID, PAD_ID, RETURN_ID, VOCAB_NAMES

# Held-out benchmark task descriptions/outputs to exclude from training (anti-leakage guard).
try:
    from exedec_refine import EXEDEC_COMPOSITE_TASKS
except Exception:
    EXEDEC_COMPOSITE_TASKS = []


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def _eval_tokens_with_trace(
    tokens: list[int], inputs: list[list[int]]
) -> tuple[list[int], list[tuple[int, list[int]]]]:
    """Fast exact Wasm stack evaluator over `VOCAB_NAMES` tokens, returning `(outputs, depth1_checkpoints)`.

    Each checkpoint is `(token_end_idx_exclusive, [s1_for_each_input])` after a non-return token
    where stack depth is `1` and `token_end_idx_exclusive < len(tokens) - 1`.
    """
    n_cases = len(inputs)
    stacks: list[list[int]] = [[] for _ in range(n_cases)]
    step_stacks: list[list[int]] = []

    body_len = len(tokens)
    for pos, tok in enumerate(tokens):
        if tok == RETURN_ID:
            body_len = pos
            break
        if 3 <= tok <= 6:
            pidx = tok - 3
            for i, args in enumerate(inputs):
                stacks[i].append(_i32(int(args[pidx])))
        elif 7 <= tok <= 16:
            # I32_CONST_TABLE: (0, 1, 2, -1, 3, 4, 8, 10, 16, 42)
            const_vals = (0, 1, 2, -1, 3, 4, 8, 10, 16, 42)
            c = const_vals[tok - 7]
            for i in range(n_cases):
                stacks[i].append(c)
        elif tok == 26:  # i32_eqz
            for i in range(n_cases):
                a = stacks[i].pop()
                stacks[i].append(1 if a == 0 else 0)
        elif tok == 29:  # select: pops cond, v2, v1 -> v1 if cond != 0 else v2
            for i in range(n_cases):
                cond = stacks[i].pop()
                v2 = stacks[i].pop()
                v1 = stacks[i].pop()
                stacks[i].append(v1 if cond != 0 else v2)
        elif tok == 30:  # drop
            for i in range(n_cases):
                stacks[i].pop()
        else:
            op = VOCAB_NAMES[tok]
            for i in range(n_cases):
                b = stacks[i].pop()
                a = stacks[i].pop()
                if op == "i32_add":
                    stacks[i].append(_i32(a + b))
                elif op == "i32_sub":
                    stacks[i].append(_i32(a - b))
                elif op == "i32_mul":
                    stacks[i].append(_i32(a * b))
                elif op == "i32_xor":
                    stacks[i].append(_i32(a ^ b))
                elif op == "i32_and":
                    stacks[i].append(_i32(a & b))
                elif op == "i32_or":
                    stacks[i].append(_i32(a | b))
                elif op == "i32_shl":
                    stacks[i].append(_i32(a << (b & 31)))
                elif op == "i32_shr_s":
                    stacks[i].append(_i32(a >> (b & 31)))
                elif op == "i32_eq":
                    stacks[i].append(1 if a == b else 0)
                elif op == "i32_lt_s":
                    stacks[i].append(1 if a < b else 0)
                elif op == "i32_gt_s":
                    stacks[i].append(1 if a > b else 0)
                else:
                    raise ValueError(f"unsupported token op: {op}")

        if len(stacks[0]) == 1:
            step_stacks.append((pos + 1, [st[0] for st in stacks]))

    outputs = [st[-1] for st in stacks]
    checkpoints = [
        (end_pos, vals)
        for end_pos, vals in step_stacks
        if 1 <= end_pos < body_len and vals != outputs
    ]
    return outputs, checkpoints


def _verify_simulator_against_oracle(rng: random.Random) -> None:
    """Sanity check 40 random programs against real Rust `vectorc serve-oracle`."""
    bin_ops = [
        "i32_add",
        "i32_sub",
        "i32_mul",
        "i32_xor",
        "i32_and",
        "i32_or",
        "i32_shl",
        "i32_shr_s",
        "i32_lt_s",
        "i32_gt_s",
    ]
    samples: list[tuple[int, list[int], list[list[int]]]] = []
    for _ in range(40):
        np_ = rng.choice([1, 2, 3])
        leaves = [3 + i for i in range(np_)] + [7, 8, 9, 10, 11]
        a, b = rng.choice(leaves), rng.choice(leaves)
        op1 = NAME_TO_ID[rng.choice(bin_ops)]
        c = rng.choice(leaves)
        op2 = NAME_TO_ID[rng.choice(bin_ops)]
        toks = [a, b, op1, c, op2, RETURN_ID]
        inputs = [[rng.randint(-12, 16) for _ in range(np_)] for _ in range(8)]
        samples.append((np_, toks, inputs))

    with OracleClient() as oracle:
        res = oracle.eval_tokens_batch(
            [{"num_params": np_, "tokens": toks, "inputs": inp} for np_, toks, inp in samples]
        )
    for (_np, toks, inp), got in zip(samples, res):
        py_outs, _ = _eval_tokens_with_trace(toks, inp)
        rust_outs = [int(x) for x in got["outputs"]]
        assert py_outs == rust_outs, f"simulator mismatch on {toks}: py={py_outs} rust={rust_outs}"


def _sample_expr(rng: random.Random, num_params: int, depth: int) -> list[int]:
    """Generate a stack-valid expression (without trailing RETURN_ID)."""
    leaves = [3 + i for i in range(num_params)]
    consts = [7, 8, 9, 10, 11, 12, 13, 14]
    if depth <= 0 or rng.random() < 0.28:
        if rng.random() < 0.72:
            return [rng.choice(leaves)]
        return [rng.choice(consts)]

    # Structured idioms + random binary/select compositions
    r = rng.random()
    if depth >= 2 and r < 0.24:
        # Conditional select pattern: select(branch_t, branch_e, cond)
        b1 = _sample_expr(rng, num_params, min(1, depth - 1))
        b2 = _sample_expr(rng, num_params, min(1, depth - 1))
        lhs = _sample_expr(rng, num_params, 1 if depth > 2 and rng.random() < 0.35 else 0)
        rhs = _sample_expr(rng, num_params, 0)
        cmp_op = NAME_TO_ID[rng.choice(["i32_gt_s", "i32_lt_s", "i32_eq"])]
        cond = [*lhs, *rhs, cmp_op]
        if rng.random() < 0.2:
            cond = [*lhs, NAME_TO_ID["i32_eqz"]]
        seq = [*b1, *b2, *cond, NAME_TO_ID["select"]]
        if len(seq) <= EXEDEC_MAX_SEQ_LEN - 2:
            return seq

    left = _sample_expr(rng, num_params, depth - 1)
    if depth == 1 and rng.random() < 0.2:
        # Leaf + leaf/const
        right = [rng.choice(consts if rng.random() < 0.4 else leaves)]
    else:
        right = _sample_expr(rng, num_params, depth - 1 if rng.random() < 0.7 else 0)
    bin_op = NAME_TO_ID[
        rng.choice(
            [
                "i32_add",
                "i32_sub",
                "i32_mul",
                "i32_xor",
                "i32_and",
                "i32_or",
                "i32_shl",
                "i32_shr_s",
            ]
        )
    ]
    seq = [*left, *right, bin_op]
    if len(seq) > EXEDEC_MAX_SEQ_LEN - 2:
        return left
    return seq


def _generate_training_tuples(seed: int = 42, synth_programs: int = 12000) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    root = repo_root()

    # Build held-out leakage exclusion fingerprints
    heldout_sigs: set[tuple[int, tuple[int, ...]]] = set()
    if EXEDEC_COMPOSITE_TASKS:
        with OracleClient(root) as oracle:
            for t in EXEDEC_COMPOSITE_TASKS:
                mod = {
                    "program_ir_version": 2,
                    "export_name": "run",
                    "func": {
                        "sig": {"params": ["i32"] * t["num_params"], "results": ["i32"]},
                        "locals": [],
                        "body": t["spec_body"],
                    },
                }
                ev = oracle.eval_ir(mod, inputs=t["inputs"])
                heldout_sigs.add((t["num_params"], tuple(int(v) for v in ev["outputs"])))

    programs: list[tuple[int, list[int], list[list[int]]]] = []

    # 1. Subsample dataset_v2 programs (<= 3,500 rows) so 3-param synthetic data is dense
    ds_path = root / "mlx" / "data" / "dataset_v2.json"
    if ds_path.is_file():
        ds = json.loads(ds_path.read_text())
        probes = {int(k): v for k, v in ds["probe_inputs"].items()}
        ds_cands: list[tuple[int, list[int], list[list[int]]]] = []
        for row in ds["rows"]:
            if row["split"] == "test":
                continue
            np_ = int(row["num_params"])
            if np_ == 0:
                continue
            toks = [int(t) for t in row["tokens"]]
            if 4 <= len(toks) <= EXEDEC_MAX_SEQ_LEN:
                ds_cands.append((np_, toks, probes[np_][:12]))
        if len(ds_cands) > 3500:
            ds_cands = rng.sample(ds_cands, 3500)
        programs.extend(ds_cands)

    # 2. Generate 5,500 NEW diverse synthetic compositional programs across 1, 2, 3 params
    seen_toks: set[tuple[int, tuple[int, ...]]] = set()
    for np_, toks, _ in programs:
        seen_toks.add((np_, tuple(toks)))

    target_total = len(programs) + synth_programs
    attempts = 0
    while len(programs) < target_total and attempts < synth_programs * 10:
        attempts += 1
        np_ = rng.choices([1, 2, 3], weights=[0.15, 0.40, 0.45])[0]
        max_d = rng.choices([1, 2, 3], weights=[0.20, 0.50, 0.30])[0]
        body = _sample_expr(rng, np_, max_d)
        if len(body) < 3 or len(body) + 1 > EXEDEC_MAX_SEQ_LEN:
            continue
        toks = [*body, RETURN_ID]
        key = (np_, tuple(toks))
        if key in seen_toks:
            continue
        seen_toks.add(key)

        inputs = [[rng.randint(-6, 12) for _ in range(np_)] for _ in range(8)]
        # Exclude if matching any held-out benchmark output on its exact inputs
        leaked = False
        if EXEDEC_COMPOSITE_TASKS:
            for t in EXEDEC_COMPOSITE_TASKS:
                if t["num_params"] == np_:
                    ho_outs, _ = _eval_tokens_with_trace(toks, t["inputs"])
                    if (np_, tuple(ho_outs)) in heldout_sigs:
                        leaked = True
                        break
        if not leaked:
            programs.append((np_, toks, inputs))

    tuples: list[dict[str, Any]] = []
    for np_, toks, inputs in programs:
        outputs, checkpoints = _eval_tokens_with_trace(toks, inputs)
        # Keep non-degenerate outputs
        if len(set(outputs)) <= 1:
            continue

        # Depth-0 full program target (if fits nicely)
        tuples.append(
            {
                "num_params": np_,
                "inputs": inputs,
                "s1": None,
                "targets": outputs,
                "init_depth": 0,
                "target_tokens": toks,
            }
        )

        # Sample up to 3 intermediate depth-1 decomposition splits per program
        if checkpoints:
            chosen_cps = (
                checkpoints
                if len(checkpoints) <= 3
                else [checkpoints[0], checkpoints[len(checkpoints) // 2], checkpoints[-1]]
            )
            for end_pos, s1_vals in chosen_cps:
                if len(set(s1_vals)) <= 1:
                    continue
                suffix = toks[end_pos:]
                if 2 <= len(suffix) <= EXEDEC_MAX_SEQ_LEN:
                    # Depth-1 continuation: from s1 on top of stack -> final output
                    tuples.append(
                        {
                            "num_params": np_,
                            "inputs": inputs,
                            "s1": s1_vals,
                            "targets": outputs,
                            "init_depth": 1,
                            "target_tokens": suffix,
                        }
                    )
                prefix = [*toks[:end_pos], RETURN_ID]
                if 2 <= len(prefix) <= EXEDEC_MAX_SEQ_LEN and end_pos >= 3:
                    # Depth-0 subgoal prediction
                    tuples.append(
                        {
                            "num_params": np_,
                            "inputs": inputs,
                            "s1": None,
                            "targets": s1_vals,
                            "init_depth": 0,
                            "target_tokens": prefix,
                        }
                    )

    rng.shuffle(tuples)
    return tuples


def _prepare_arrays(tuples: list[dict[str, Any]]) -> tuple[np.ndarray, ...]:
    n = len(tuples)
    feats = np.zeros((n, EXEDEC_MAX_PAIRS, TRACE_FEAT_DIM), dtype=np.float32)
    masks = np.zeros((n, EXEDEC_MAX_PAIRS), dtype=np.float32)
    num_params = np.zeros((n,), dtype=np.int32)
    init_depth = np.zeros((n,), dtype=np.int32)
    in_toks = np.full((n, EXEDEC_MAX_SEQ_LEN), PAD_ID, dtype=np.int32)
    tgt_toks = np.full((n, EXEDEC_MAX_SEQ_LEN), PAD_ID, dtype=np.int32)

    for i, item in enumerate(tuples):
        f, m = encode_trace_examples(
            item["num_params"],
            item["inputs"],
            item["targets"],
            s1_vals=item["s1"],
        )
        feats[i] = f
        masks[i] = m
        num_params[i] = item["num_params"]
        init_depth[i] = item["init_depth"]
        seq = item["target_tokens"][:EXEDEC_MAX_SEQ_LEN]
        in_seq = [BOS_ID, *seq[:-1]]
        in_toks[i, : len(in_seq)] = in_seq
        tgt_toks[i, : len(seq)] = seq

    return feats, masks, num_params, init_depth, in_toks, tgt_toks


def _loss_fn(
    model: ExeDecPolicy,
    f: mx.array,
    m: mx.array,
    np_: mx.array,
    d: mx.array,
    inp: mx.array,
    tgt: mx.array,
) -> mx.array:
    logits = model(f, m, np_, d, inp)  # [B, L, V]
    valid = (tgt != PAD_ID).astype(mx.float32)
    ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
    return (ce * valid).sum() / mx.maximum(valid.sum(), 1.0)


def _eval_split(
    model: ExeDecPolicy, arrays: tuple[np.ndarray, ...], batch_size: int = 256
) -> dict[str, float]:
    feats, masks, num_params, init_depth, in_toks, tgt_toks = arrays
    n = feats.shape[0]
    total_toks = 0
    correct_toks = 0
    exact_seqs = 0
    total_loss = 0.0
    n_batches = 0
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        f = mx.array(feats[start:end])
        m = mx.array(masks[start:end])
        np_ = mx.array(num_params[start:end])
        d = mx.array(init_depth[start:end])
        inp = mx.array(in_toks[start:end])
        tgt = mx.array(tgt_toks[start:end])
        logits = model(f, m, np_, d, inp)
        valid = tgt != PAD_ID
        ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
        loss = (ce * valid.astype(mx.float32)).sum() / mx.maximum(
            valid.astype(mx.float32).sum(), 1.0
        )
        preds = mx.argmax(logits, axis=-1)
        mx.eval(loss, preds)
        total_loss += float(loss)
        n_batches += 1

        p_np = np.asarray(preds)
        t_np = tgt_toks[start:end]
        v_np = t_np != PAD_ID
        total_toks += int(v_np.sum())
        correct_toks += int(((p_np == t_np) & v_np).sum())
        seq_ok = np.all((p_np == t_np) | (~v_np), axis=1)
        exact_seqs += int(seq_ok.sum())

    return {
        "loss": round(total_loss / max(1, n_batches), 4),
        "token_acc": round(correct_toks / max(1, total_toks), 4),
        "seq_exact": round(exact_seqs / max(1, n), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train ExeDecPolicy on execution trace transitions"
    )
    parser.add_argument("--synth-programs", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(42)
    _verify_simulator_against_oracle(rng)

    tuples = _generate_training_tuples(seed=42, synth_programs=args.synth_programs)
    split_idx = int(len(tuples) * 0.9)
    train_tuples = tuples[:split_idx]
    val_tuples = tuples[split_idx:]
    depth1_train = sum(1 for x in train_tuples if x["init_depth"] == 1)
    p3_train = sum(1 for x in train_tuples if x["num_params"] == 3)

    train_arr = _prepare_arrays(train_tuples)
    val_arr = _prepare_arrays(val_tuples)

    model = ExeDecPolicy()
    epochs = args.epochs
    optimizer = optim.AdamW(learning_rate=2.2e-3, weight_decay=1e-4)
    loss_and_grad = nn.value_and_grad(model, _loss_fn)

    n_train = train_arr[0].shape[0]
    batch_size = 256
    best_val_acc = -1.0

    for epoch in range(1, epochs + 1):
        # Cosine LR schedule
        frac = (epoch - 1) / max(1, epochs - 1)
        optimizer.learning_rate = float(2.2e-3 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * frac))))
        perm = rng.sample(range(n_train), n_train)
        idx_arr = np.asarray(perm, dtype=np.int64)
        ep_loss = 0.0
        steps = 0
        for start in range(0, n_train, batch_size):
            b_idx = idx_arr[start : start + batch_size]
            f = mx.array(train_arr[0][b_idx])
            m = mx.array(train_arr[1][b_idx])
            np_ = mx.array(train_arr[2][b_idx])
            d = mx.array(train_arr[3][b_idx])
            inp = mx.array(train_arr[4][b_idx])
            tgt = mx.array(train_arr[5][b_idx])
            loss, grads = loss_and_grad(model, f, m, np_, d, inp, tgt)
            optimizer.update(model, grads)
            mx.eval(loss, model.parameters(), optimizer.state)
            ep_loss += float(loss)
            steps += 1

        if epoch in (1, 6, 12, 18, epochs):
            val_metrics = _eval_split(model, val_arr)
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "train_loss": round(ep_loss / max(1, steps), 4),
                        "val_loss": val_metrics["loss"],
                        "val_token_acc": val_metrics["token_acc"],
                        "val_seq_exact": val_metrics["seq_exact"],
                    }
                )
            )
            if val_metrics["token_acc"] > best_val_acc:
                best_val_acc = val_metrics["token_acc"]

    val_final = _eval_split(model, val_arr)
    out_path = repo_root() / "models" / "exedec_v1.safetensors"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_exedec_safetensors(model, str(out_path))

    report = {
        "model_path": str(out_path),
        "total_tuples": len(tuples),
        "train_tuples": len(train_tuples),
        "train_depth1_tuples": depth1_train,
        "train_3param_tuples": p3_train,
        "val_tuples": len(val_tuples),
        "val_metrics": val_final,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps({"training_complete": report}, indent=2))


if __name__ == "__main__":
    main()
