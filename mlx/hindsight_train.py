#!/usr/bin/env python3
"""SOAR-style Hindsight Experience Replay + E-Graph Canonicalized MLX training.

1. Uses ``dataset_v2.json`` (Rust `egg` e-graph canonicalized).
2. Runs bounded CEM latent search on training specs to harvest newly discovered,
   canonicalized programs evaluated via ``vectorc serve-oracle``.
3. Filters harvested (program, I/O behavior) pairs strictly by ``split == "train"``
   to guarantee zero leakage into validation or test splits.
4. Trains ``SpecEncoder + IREncoder + LatentProgramTransformer`` jointly on Apple
   Silicon MLX and promotes new ``.safetensors`` weights only if validation greedy
   execution accuracy improves over the existing checkpoint.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from gen_dataset import PROBE_INPUTS, split_for_behavior
from latent_search import cem_latent_search, encode_initial_z
from model import (
    MAX_SPEC_PAIRS,
    IREncoder,
    LatentProgramTransformer,
    SpecEncoder,
    encode_spec_pairs,
    load_decoder_safetensors,
    load_encoder_safetensors,
    save_decoder_safetensors,
    save_encoder_safetensors,
)
from oracle_client import OracleClient, repo_root
from train_mlx import export_benchmark_z_fixtures, prepare_tensors, sample_batch
from vocab import PAD_ID


def harvest_soar_hindsight(
    encoder: SpecEncoder,
    decoder: LatentProgramTransformer,
    oracle: OracleClient,
    train_rows: list[dict],
    existing_behaviors: set[tuple[int, tuple[int, ...]]],
    *,
    num_tasks: int = 240,
    seed: int = 13,
) -> list[dict]:
    rng = random.Random(seed)
    # Focus search compute on multi-token non-trivial training behaviors.
    pool = [r for r in train_rows if len(r["tokens"]) >= 5]
    if len(pool) > num_tasks:
        pool = rng.sample(pool, num_tasks)

    sink: set[tuple[int, tuple[int, ...]]] = set()
    for idx, row in enumerate(pool):
        np_ = int(row["num_params"])
        ins = (
            PROBE_INPUTS[str(np_)]
            if isinstance(next(iter(PROBE_INPUTS.keys())), str)
            else PROBE_INPUTS[np_]
        )
        cases = [{"args": a, "expect_i32": int(y)} for a, y in zip(ins, row["outputs"])]
        z0 = encode_initial_z(encoder, np_, cases)
        cem_latent_search(
            decoder,
            oracle,
            np_,
            cases,
            init_z=z0,
            pop_size=40,
            elite_k=6,
            max_iters=8,
            seed=seed + idx,
            hindsight_sink=sink,
        )

    harvested = sorted(sink)
    if not harvested:
        return []

    # Canonicalize harvested programs via Rust `egg` e-graphs, then evaluate on PROBE_INPUTS.
    batch_size = 512
    replay_by_behavior: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for start in range(0, len(harvested), batch_size):
        chunk = harvested[start : start + batch_size]
        canon_req = [{"num_params": np_, "tokens": list(toks)} for np_, toks in chunk]
        canon_res = oracle.canonicalize_tokens_batch(canon_req)

        eval_req = []
        canon_seqs = []
        for (np_, toks), cres in zip(chunk, canon_res):
            c_toks = [int(t) for t in cres["tokens"]] if cres.get("ok") else list(toks)
            inputs = PROBE_INPUTS[np_]
            eval_req.append({"num_params": np_, "tokens": c_toks, "inputs": inputs, "fuel": 50_000})
            canon_seqs.append((np_, c_toks))

        eval_res = oracle.eval_tokens_batch(eval_req)
        for (np_, c_toks), eres in zip(canon_seqs, eval_res):
            if not eres.get("ok"):
                continue
            outs = tuple(int(v) for v in eres["outputs"])
            if split_for_behavior(np_, outs) != "train":
                continue
            key = (np_, outs)
            if key in existing_behaviors:
                continue
            prev = replay_by_behavior.get(key)
            if (
                prev is None
                or len(c_toks) < len(prev)
                or (len(c_toks) == len(prev) and c_toks < prev)
            ):
                replay_by_behavior[key] = c_toks

    return [
        {"num_params": np_, "tokens": toks, "outputs": list(outs), "split": "train"}
        for (np_, outs), toks in replay_by_behavior.items()
    ]


def eval_val_greedy_exact(
    encoder: SpecEncoder,
    decoder: LatentProgramTransformer,
    oracle: OracleClient,
    val_rows: list[dict],
    probe_inputs: dict[str, list[list[int]]],
) -> tuple[float, int, int]:
    exact = 0
    total_rate = 0.0
    batch_size = 64
    for start in range(0, len(val_rows), batch_size):
        chunk = val_rows[start : start + batch_size]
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
        res_list = oracle.eval_tokens_batch(eval_items)
        for res in res_list:
            ex = float(res["execute_rate"])
            total_rate += ex
            if ex >= 1.0:
                exact += 1
    n = max(1, len(val_rows))
    return total_rate / n, exact, len(val_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path(__file__).resolve().parent / "data" / "dataset_v2.json"
    )
    parser.add_argument("--hindsight-tasks", type=int, default=220)
    parser.add_argument("--epochs", type=int, default=95)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--noise-std", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    mx.random.seed(args.seed)
    rng = random.Random(args.seed)
    root = repo_root()
    raw = json.loads(args.dataset.read_text(encoding="utf-8"))
    probe_inputs = raw["probe_inputs"]
    train_rows = [r for r in raw["rows"] if r["split"] == "train"]
    val_rows = [r for r in raw["rows"] if r["split"] == "val"]

    dec_path = root / "models" / "decoder_v1.safetensors"
    enc_path = root / "models" / "spec_encoder_v1.safetensors"
    base_dec = load_decoder_safetensors(str(dec_path))
    base_enc = load_encoder_safetensors(str(enc_path))

    existing_behaviors = {
        (int(r["num_params"]), tuple(int(y) for y in r["outputs"])) for r in raw["rows"]
    }

    with OracleClient(root) as oracle:
        base_val_rate, base_val_exact, n_val = eval_val_greedy_exact(
            base_enc, base_dec, oracle, val_rows, probe_inputs
        )
        print(
            f"Baseline on val ({n_val}): greedy_exec={base_val_rate:.4f} exact={base_val_exact}/{n_val}"
        )

        t_h0 = time.perf_counter()
        replay_rows = harvest_soar_hindsight(
            base_enc,
            base_dec,
            oracle,
            train_rows,
            existing_behaviors,
            num_tasks=args.hindsight_tasks,
            seed=args.seed,
        )
        print(
            f"SOAR Hindsight harvested {len(replay_rows)} new canonical train-only behaviors "
            f"in {time.perf_counter() - t_h0:.2f}s"
        )

    combined_train_rows = train_rows + replay_rows
    train_items = prepare_tensors(combined_train_rows, probe_inputs)
    val_items = prepare_tensors(val_rows, probe_inputs)

    encoder = SpecEncoder()
    ir_encoder = IREncoder()
    decoder = LatentProgramTransformer()

    class JointModel(nn.Module):
        def __init__(
            self, enc: SpecEncoder, ir_enc: IREncoder, dec: LatentProgramTransformer
        ) -> None:
            super().__init__()
            self.enc = enc
            self.ir_enc = ir_enc
            self.dec = dec

    bundle = JointModel(encoder, ir_encoder, decoder)

    def loss_fn(
        model_bundle: JointModel,
        pf: mx.array,
        pm: mx.array,
        nps: mx.array,
        inp: mx.array,
        tgt: mx.array,
        noise_std: float,
    ) -> mx.array:
        valid = (tgt != PAD_ID).astype(mx.float32)
        denom = mx.maximum(valid.sum(), 1.0)

        z_prog = model_bundle.ir_enc(tgt, nps)
        z_prog_noisy = z_prog + noise_std * mx.random.normal(z_prog.shape)
        logits_ae = model_bundle.dec.forward_logits(z_prog_noisy, nps, inp)
        ce_ae = (nn.losses.cross_entropy(logits_ae, tgt, reduction="none") * valid).sum() / denom

        z_spec = model_bundle.enc(pf, pm, nps)
        z_spec_noisy = z_spec + 0.04 * mx.random.normal(z_spec.shape)
        logits_spec = model_bundle.dec.forward_logits(z_spec_noisy, nps, inp)
        ce_spec = (
            nn.losses.cross_entropy(logits_spec, tgt, reduction="none") * valid
        ).sum() / denom
        align = mx.mean((z_spec - mx.stop_gradient(z_prog)) ** 2)
        return ce_ae + 1.25 * ce_spec + 1.0 * align

    steps_per_epoch = max(1, (len(train_items) + args.batch_size - 1) // args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    lr_schedule = optim.cosine_decay(args.lr, total_steps, end=args.lr * 0.05)
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=1e-4)
    loss_and_grad = nn.value_and_grad(bundle, loss_fn)

    cand_dec_path = root / "models" / "decoder_phase1_cand.safetensors"
    cand_enc_path = root / "models" / "spec_encoder_phase1_cand.safetensors"
    best_val_seq_acc = -1.0

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_items)))
        rng.shuffle(order)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, len(order), args.batch_size):
            batch_idx = order[start : start + args.batch_size]
            pf, pm, nps, inp, tgt = sample_batch(train_items, batch_idx, rng, random_k=True)
            loss, grads = loss_and_grad(bundle, pf, pm, nps, inp, tgt, args.noise_std)
            optimizer.update(bundle, grads)
            mx.eval(bundle, optimizer.state, loss)
            ep_loss += float(loss.item())
            n_batches += 1

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            val_idx = list(range(len(val_items)))
            pf, pm, nps, inp, tgt = sample_batch(val_items, val_idx, rng, random_k=False)
            z_val = encoder(pf, pm, nps)
            logits = decoder.forward_logits(z_val, nps, inp)
            preds = mx.argmax(logits, axis=-1)
            mask = tgt != PAD_ID
            tok_acc = float((mx.sum((preds == tgt) * mask) / mx.maximum(mx.sum(mask), 1)).item())
            seq_eq = mx.all((preds == tgt) | (~mask), axis=-1)
            seq_acc = float(mx.mean(seq_eq.astype(mx.float32)).item())
            print(
                f"epoch {epoch:02d}/{args.epochs} | loss={ep_loss / n_batches:.4f} "
                f"| val_tok={tok_acc:.3f} | val_seq={seq_acc:.3f} | t={time.perf_counter() - t0:.1f}s"
            )
            if seq_acc >= best_val_seq_acc:
                best_val_seq_acc = seq_acc
                save_decoder_safetensors(decoder, str(cand_dec_path))
                save_encoder_safetensors(encoder, str(cand_enc_path))

    cand_dec = load_decoder_safetensors(str(cand_dec_path))
    cand_enc = load_encoder_safetensors(str(cand_enc_path))
    with OracleClient(root) as oracle:
        new_val_rate, new_val_exact, _ = eval_val_greedy_exact(
            cand_enc, cand_dec, oracle, val_rows, probe_inputs
        )
    print(
        f"Candidate on val ({n_val}): greedy_exec={new_val_rate:.4f} exact={new_val_exact}/{n_val} "
        f"(vs baseline {base_val_rate:.4f}, exact {base_val_exact}/{n_val})"
    )

    promoted = (new_val_exact > base_val_exact) or (
        new_val_exact == base_val_exact and new_val_rate >= base_val_rate
    )
    if promoted:
        cand_dec_path.replace(dec_path)
        cand_enc_path.replace(enc_path)
        export_benchmark_z_fixtures(cand_enc, root)
        print(
            "Promoted Phase 1 checkpoint -> models/decoder_v1.safetensors & models/spec_encoder_v1.safetensors"
        )
    else:
        cand_dec_path.unlink(missing_ok=True)
        cand_enc_path.unlink(missing_ok=True)
        print("Kept existing v1 checkpoint (candidate did not beat baseline on val).")

    try:
        dataset_label = str(args.dataset.resolve().relative_to(root.resolve()))
    except ValueError:
        dataset_label = str(args.dataset)
    summary = {
        "dataset": dataset_label,
        "train_base": len(train_rows),
        "soar_hindsight_added": len(replay_rows),
        "val_size": n_val,
        "baseline_val": {"greedy_exec": round(base_val_rate, 4), "exact": base_val_exact},
        "candidate_val": {"greedy_exec": round(new_val_rate, 4), "exact": new_val_exact},
        "promoted": promoted,
    }
    out_summary = root / "benchmarks" / "results" / "hindsight_train_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
