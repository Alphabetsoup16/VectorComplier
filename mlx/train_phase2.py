#!/usr/bin/env python3
"""Phase 2 MLX Training: Set-Transformer SpecEncoderV2 + NeuralExecutionSurrogate + GRPO/RLEF.

Stage 1: Joint supervised training on ``dataset_v2.json`` (Rust `egg` canonicalized)
         optimizing VAE + SpecEncoderV2 + LatentProgramTransformer + NeuralExecutionSurrogate.
Stage 2: Execution-grounded GRPO/RLEF fine-tuning directly against ``vectorc serve-oracle``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from hindsight_train import eval_val_greedy_exact
from model import (
    ARG_FEAT_DIM,
    MAX_SEQ_LEN,
    MAX_SPEC_PAIRS,
    PAIR_FEAT_DIM,
    SURROGATE_BITS,
    IREncoder,
    LatentProgramTransformer,
    NeuralExecutionSurrogate,
    SpecEncoderV2,
    encode_arg_feats,
    encode_spec_pairs,
    encode_target_outputs,
    load_decoder_safetensors,
    load_encoder_safetensors,
    save_decoder_safetensors,
    save_encoder_safetensors,
    save_surrogate_safetensors,
    surrogate_loss,
)
from oracle_client import OracleClient, repo_root
from train_mlx import export_benchmark_z_fixtures
from vocab import BOS_ID, PAD_ID


def prepare_phase2_tensors(
    rows: list[dict], probe_inputs: dict[str, list[list[int]]]
) -> list[dict]:
    prepared = []
    for r in rows:
        np_ = int(r["num_params"])
        ins = probe_inputs[str(np_)]
        outs = [int(y) for y in r["outputs"]]
        pairs = list(zip(ins, outs))
        pf, pm = encode_spec_pairs(np_, pairs, MAX_SPEC_PAIRS)
        af, _ = encode_arg_feats(np_, ins, MAX_SPEC_PAIRS)
        tslog, tbits = encode_target_outputs(outs, MAX_SPEC_PAIRS)
        toks = r["tokens"]
        L = len(toks)
        inp = [BOS_ID] + toks[:-1] + [PAD_ID] * (MAX_SEQ_LEN - L)
        tgt = toks + [PAD_ID] * (MAX_SEQ_LEN - L)
        prepared.append(
            {
                "num_params": np_,
                "pairs": pairs,
                "pf": pf,
                "pm": pm,
                "af": af,
                "tslog": tslog,
                "tbits": tbits,
                "inp": np.asarray(inp[:MAX_SEQ_LEN], dtype=np.int32),
                "tgt": np.asarray(tgt[:MAX_SEQ_LEN], dtype=np.int32),
                "outputs": outs,
                "tokens": toks,
            }
        )
    return prepared


def sample_p2_batch(
    items: list[dict],
    indices: list[int],
    rng: random.Random,
    *,
    random_k: bool,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    B = len(indices)
    pf = np.zeros((B, MAX_SPEC_PAIRS, PAIR_FEAT_DIM), dtype=np.float32)
    pm = np.zeros((B, MAX_SPEC_PAIRS), dtype=np.float32)
    af = np.zeros((B, MAX_SPEC_PAIRS, ARG_FEAT_DIM), dtype=np.float32)
    tslog = np.zeros((B, MAX_SPEC_PAIRS), dtype=np.float32)
    tbits = np.zeros((B, MAX_SPEC_PAIRS, SURROGATE_BITS), dtype=np.float32)
    nps = np.zeros((B,), dtype=np.int32)
    inps = np.zeros((B, MAX_SEQ_LEN), dtype=np.int32)
    tgts = np.zeros((B, MAX_SEQ_LEN), dtype=np.int32)

    for b, idx in enumerate(indices):
        it = items[idx]
        np_ = it["num_params"]
        nps[b] = np_
        inps[b] = it["inp"]
        tgts[b] = it["tgt"]
        af[b] = it["af"]
        tslog[b] = it["tslog"]
        tbits[b] = it["tbits"]
        if random_k and len(it["pairs"]) > 1:
            k = rng.randint(min(4, len(it["pairs"])), len(it["pairs"]))
            sub = rng.sample(it["pairs"], k)
            f, m = encode_spec_pairs(np_, sub, MAX_SPEC_PAIRS)
            pf[b] = f
            pm[b] = m
        else:
            pf[b] = it["pf"]
            pm[b] = it["pm"]

    return (
        mx.array(pf),
        mx.array(pm),
        mx.array(af),
        mx.array(tslog),
        mx.array(tbits),
        mx.array(nps),
        mx.array(inps),
        mx.array(tgts),
    )


class Phase2Bundle(nn.Module):
    def __init__(
        self,
        enc: SpecEncoderV2,
        ir_enc: IREncoder,
        dec: LatentProgramTransformer,
        surr: NeuralExecutionSurrogate,
    ) -> None:
        super().__init__()
        self.enc = enc
        self.ir_enc = ir_enc
        self.dec = dec
        self.surr = surr


def run_grpo_stage(
    bundle: Phase2Bundle,
    train_items: list[dict],
    val_rows: list[dict],
    probe_inputs: dict[str, list[list[int]]],
    oracle: OracleClient,
    *,
    steps: int = 120,
    specs_per_step: int = 12,
    group_size: int = 6,
    lr: float = 3.5e-4,
    seed: int = 99,
) -> dict:
    """Execution-grounded GRPO policy optimization against live Wasmtime rewards."""
    rng = random.Random(seed)

    # Train SpecEncoderV2 + Decoder jointly via GRPO; keep IREncoder & Surrogate frozen.
    class PolicyPair(nn.Module):
        def __init__(self, enc: SpecEncoderV2, dec: LatentProgramTransformer) -> None:
            super().__init__()
            self.enc = enc
            self.dec = dec

    policy = PolicyPair(bundle.enc, bundle.dec)
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=1e-4)

    def grpo_loss(
        pol: PolicyPair,
        roll_pf: mx.array,
        roll_pm: mx.array,
        roll_nps: mx.array,
        roll_inp: mx.array,
        roll_tgt: mx.array,
        roll_adv: mx.array,
        anch_pf: mx.array,
        anch_pm: mx.array,
        anch_nps: mx.array,
        anch_inp: mx.array,
        anch_tgt: mx.array,
    ) -> mx.array:
        z_r = pol.enc(roll_pf, roll_pm, roll_nps)
        logits_r = pol.dec.forward_logits(z_r, roll_nps, roll_inp)
        mask_r = (roll_tgt != PAD_ID).astype(mx.float32)
        nll = nn.losses.cross_entropy(logits_r, roll_tgt, reduction="none") * mask_r
        seq_nll = nll.sum(axis=1) / mx.maximum(mask_r.sum(axis=1), 1.0)
        # Positive advantage decreases NLL (increases log probability of trajectory).
        pg_loss = mx.mean(roll_adv * seq_nll)

        # Supervised KL/CE anchor prevents entropy collapse.
        z_a = pol.enc(anch_pf, anch_pm, anch_nps)
        logits_a = pol.dec.forward_logits(z_a, anch_nps, anch_inp)
        mask_a = (anch_tgt != PAD_ID).astype(mx.float32)
        ce_a = (
            nn.losses.cross_entropy(logits_a, anch_tgt, reduction="none") * mask_a
        ).sum() / mx.maximum(mask_a.sum(), 1.0)
        return pg_loss + 0.35 * ce_a

    val_and_grad = nn.value_and_grad(policy, grpo_loss)

    mean_rewards = []
    exact_fracs = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        picked = rng.sample(train_items, specs_per_step)
        roll_pf_list, roll_pm_list, roll_nps_list = [], [], []
        roll_inp_list, roll_tgt_list, roll_adv_list = [], [], []

        # Encode specs in one batch
        pf_b = mx.array(np.stack([it["pf"] for it in picked], axis=0))
        pm_b = mx.array(np.stack([it["pm"] for it in picked], axis=0))
        nps_b = mx.array(np.asarray([it["num_params"] for it in picked], dtype=np.int32))
        z_b = policy.enc(pf_b, pm_b, nps_b)
        mx.eval(z_b)

        oracle_items = []
        raw_rollouts = []
        for s_idx, it in enumerate(picked):
            np_ = it["num_params"]
            ins = probe_inputs[str(np_)]
            cases = [{"args": a, "expect_i32": int(y)} for a, y in zip(ins, it["outputs"])]
            z_rep = mx.broadcast_to(z_b[s_idx : s_idx + 1], (group_size, int(z_b.shape[-1])))
            seqs = policy.dec.decode_batch_masked(z_rep, np_, temperature=0.85)
            for seq in seqs:
                oracle_items.append(
                    {"num_params": np_, "tokens": seq, "cases": cases, "fuel": 50_000}
                )
                raw_rollouts.append((s_idx, it, seq))

        oracle_res = oracle.eval_tokens_batch(oracle_items)

        # Group rewards & normalized advantages per spec
        rewards_by_spec: list[list[float]] = [[] for _ in range(specs_per_step)]
        step_exact = 0
        for (s_idx, it, seq), res in zip(raw_rollouts, oracle_res):
            ex_rate = float(res.get("execute_rate", 0.0))
            if ex_rate >= 1.0:
                step_exact += 1
            outs = res.get("outputs", [])
            err = 0.0
            for got, expect in zip(outs, it["outputs"]):
                err += 25.0 if got is None else math.log1p(abs(int(got) - int(expect)))
            mean_err = err / max(1, len(it["outputs"]))
            rew = (
                1.0 * float(bool(res.get("ok")))
                + 0.6 * ex_rate
                - 0.08 * mean_err
                - 0.008 * len(seq)
            )
            rewards_by_spec[s_idx].append(rew)

        all_rew = [r for grp in rewards_by_spec for r in grp]
        mean_rewards.append(sum(all_rew) / max(1, len(all_rew)))
        exact_fracs.append(step_exact / max(1, len(raw_rollouts)))

        for idx_r, (s_idx, it, seq) in enumerate(raw_rollouts):
            grp = rewards_by_spec[s_idx]
            mu_g = sum(grp) / len(grp)
            var_g = sum((r - mu_g) ** 2 for r in grp) / len(grp)
            std_g = math.sqrt(var_g) + 1e-4
            r_cur = grp[idx_r % group_size]
            adv = max(-2.5, min(2.5, (r_cur - mu_g) / std_g))

            L = len(seq)
            inp = ([BOS_ID] + seq[:-1] + [PAD_ID] * (MAX_SEQ_LEN - L))[:MAX_SEQ_LEN]
            tgt = (seq + [PAD_ID] * (MAX_SEQ_LEN - L))[:MAX_SEQ_LEN]
            roll_pf_list.append(it["pf"])
            roll_pm_list.append(it["pm"])
            roll_nps_list.append(it["num_params"])
            roll_inp_list.append(inp)
            roll_tgt_list.append(tgt)
            roll_adv_list.append(adv)

        anch_idx = rng.sample(range(len(train_items)), min(64, len(train_items)))
        a_pf, a_pm, _af, _ts, _tb, a_nps, a_inp, a_tgt = sample_p2_batch(
            train_items, anch_idx, rng, random_k=True
        )

        loss, grads = val_and_grad(
            policy,
            mx.array(np.stack(roll_pf_list, axis=0)),
            mx.array(np.stack(roll_pm_list, axis=0)),
            mx.array(np.asarray(roll_nps_list, dtype=np.int32)),
            mx.array(np.asarray(roll_inp_list, dtype=np.int32)),
            mx.array(np.asarray(roll_tgt_list, dtype=np.int32)),
            mx.array(np.asarray(roll_adv_list, dtype=np.float32)),
            a_pf,
            a_pm,
            a_nps,
            a_inp,
            a_tgt,
        )
        optimizer.update(policy, grads)
        mx.eval(policy, optimizer.state, loss)

        if step == 1 or step % 30 == 0 or step == steps:
            vr, vx, nv = eval_val_greedy_exact(
                bundle.enc, bundle.dec, oracle, val_rows, probe_inputs
            )
            print(
                f"  GRPO step {step:03d}/{steps} | rew={mean_rewards[-1]:.3f} "
                f"| roll_exact={exact_fracs[-1]:.3f} | val_exec={vr:.4f} exact={vx}/{nv} | t={time.perf_counter() - t0:.1f}s"
            )

    return {
        "steps": steps,
        "initial_mean_reward": round(mean_rewards[0], 4),
        "final_mean_reward": round(mean_rewards[-1], 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path(__file__).resolve().parent / "data" / "dataset_v2.json"
    )
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--grpo-steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()

    mx.random.seed(args.seed)
    rng = random.Random(args.seed)
    root = repo_root()

    raw = json.loads(args.dataset.read_text(encoding="utf-8"))
    probe_inputs = raw["probe_inputs"]
    train_rows = [r for r in raw["rows"] if r["split"] == "train"]
    val_rows = [r for r in raw["rows"] if r["split"] == "val"]

    train_items = prepare_phase2_tensors(train_rows, probe_inputs)

    dec_path = root / "models" / "decoder_v1.safetensors"
    enc_path = root / "models" / "spec_encoder_v1.safetensors"
    surr_path = root / "models" / "neural_executor_v1.safetensors"
    base_dec = load_decoder_safetensors(str(dec_path))
    base_enc = load_encoder_safetensors(str(enc_path))

    with OracleClient(root) as oracle:
        base_vr, base_vx, n_val = eval_val_greedy_exact(
            base_enc, base_dec, oracle, val_rows, probe_inputs
        )
    print(f"Baseline v1 on val ({n_val}): greedy_exec={base_vr:.4f} exact={base_vx}/{n_val}")
    print(
        f"Stage 1: Training SpecEncoderV2 + Surrogate + Transformer on {len(train_items)} canonical train rows..."
    )

    bundle = Phase2Bundle(
        SpecEncoderV2(), IREncoder(), LatentProgramTransformer(), NeuralExecutionSurrogate()
    )

    def s1_loss(
        b: Phase2Bundle,
        pf: mx.array,
        pm: mx.array,
        af: mx.array,
        tslog: mx.array,
        tbits: mx.array,
        nps: mx.array,
        inp: mx.array,
        tgt: mx.array,
    ) -> mx.array:
        valid = (tgt != PAD_ID).astype(mx.float32)
        denom = mx.maximum(valid.sum(), 1.0)
        full_mask = mx.ones_like(pm)

        z_prog = b.ir_enc(tgt, nps)
        logits_ae = b.dec.forward_logits(z_prog + 0.10 * mx.random.normal(z_prog.shape), nps, inp)
        ce_ae = (nn.losses.cross_entropy(logits_ae, tgt, reduction="none") * valid).sum() / denom

        z_spec = b.enc(pf, pm, nps)
        logits_sp = b.dec.forward_logits(z_spec + 0.04 * mx.random.normal(z_spec.shape), nps, inp)
        ce_sp = (nn.losses.cross_entropy(logits_sp, tgt, reduction="none") * valid).sum() / denom
        align = mx.mean((z_spec - mx.stop_gradient(z_prog)) ** 2)

        ps1, pb1 = b.surr(mx.stop_gradient(z_prog), nps, af)
        ps2, pb2 = b.surr(mx.stop_gradient(z_spec), nps, af)
        lsurr = 0.5 * (
            surrogate_loss(ps1, pb1, tslog, tbits, full_mask)
            + surrogate_loss(ps2, pb2, tslog, tbits, full_mask)
        )
        return ce_ae + 1.25 * ce_sp + 1.0 * align + 0.35 * lsurr

    steps_per_ep = max(1, (len(train_items) + args.batch_size - 1) // args.batch_size)
    warmup_steps = min(5 * steps_per_ep, (args.epochs * steps_per_ep) // 10)
    warmup_sched = optim.linear_schedule(1e-5, args.lr, steps=max(1, warmup_steps))
    decay_sched = optim.cosine_decay(
        args.lr, max(1, args.epochs * steps_per_ep - warmup_steps), end=args.lr * 0.05
    )
    lr_sched = optim.join_schedules([warmup_sched, decay_sched], [warmup_steps])
    opt1 = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)
    val_grad1 = nn.value_and_grad(bundle, s1_loss)

    cand_dec = root / "models" / "decoder_p2_cand.safetensors"
    cand_enc = root / "models" / "spec_encoder_p2_cand.safetensors"
    best_s1_exact = -1
    best_s1_rate = -1.0

    t0 = time.perf_counter()
    with OracleClient(root) as oracle:
        for epoch in range(1, args.epochs + 1):
            order = list(range(len(train_items)))
            rng.shuffle(order)
            ep_loss = 0.0
            nb = 0
            for start in range(0, len(order), args.batch_size):
                bidx = order[start : start + args.batch_size]
                pf, pm, af, tslog, tbits, nps, inp, tgt = sample_p2_batch(
                    train_items, bidx, rng, random_k=True
                )
                loss, grads = val_grad1(bundle, pf, pm, af, tslog, tbits, nps, inp, tgt)
                grads, _ = optim.clip_grad_norm(grads, 1.0)
                opt1.update(bundle, grads)
                mx.eval(bundle, opt1.state, loss)
                ep_loss += float(loss.item())
                nb += 1

            if epoch == 1 or epoch % 15 == 0 or epoch == args.epochs:
                vr, vx, _ = eval_val_greedy_exact(
                    bundle.enc, bundle.dec, oracle, val_rows, probe_inputs
                )
                print(
                    f"  ep {epoch:02d}/{args.epochs} | loss={ep_loss / nb:.4f} "
                    f"| val_exec={vr:.4f} exact={vx}/{n_val} | t={time.perf_counter() - t0:.1f}s"
                )
                if vx > best_s1_exact or (vx == best_s1_exact and vr >= best_s1_rate):
                    best_s1_exact = vx
                    best_s1_rate = vr
                    save_decoder_safetensors(bundle.dec, str(cand_dec))
                    save_encoder_safetensors(bundle.enc, str(cand_enc))
                    save_surrogate_safetensors(bundle.surr, str(surr_path))

        # Restore best Stage-1 weights before GRPO fine-tuning
        bundle.dec = load_decoder_safetensors(str(cand_dec))
        bundle.enc = load_encoder_safetensors(str(cand_enc))
        s1_vr, s1_vx, _ = eval_val_greedy_exact(
            bundle.enc, bundle.dec, oracle, val_rows, probe_inputs
        )
        print(f"Stage 1 best on val: greedy_exec={s1_vr:.4f} exact={s1_vx}/{n_val}")

        print(f"Stage 2: Execution-grounded GRPO ({args.grpo_steps} steps via serve-oracle)...")
        grpo_info = run_grpo_stage(
            bundle,
            train_items,
            val_rows,
            probe_inputs,
            oracle,
            steps=args.grpo_steps,
            seed=args.seed + 50,
        )
        s2_vr, s2_vx, _ = eval_val_greedy_exact(
            bundle.enc, bundle.dec, oracle, val_rows, probe_inputs
        )
        print(f"Stage 2 (post-GRPO) on val: greedy_exec={s2_vr:.4f} exact={s2_vx}/{n_val}")

    # Pick stronger of Stage 1 and Stage 2 on validation, then gate against v1 baseline.
    final_vr, final_vx = (s2_vr, s2_vx)
    if (s1_vx > s2_vx) or (s1_vx == s2_vx and s1_vr > s2_vr):
        final_vr, final_vx = s1_vr, s1_vx
    else:
        save_decoder_safetensors(bundle.dec, str(cand_dec))
        save_encoder_safetensors(bundle.enc, str(cand_enc))

    promoted = (final_vx > base_vx) or (final_vx == base_vx and final_vr >= base_vr)
    if promoted:
        cand_dec.replace(dec_path)
        cand_enc.replace(enc_path)
        best_enc = load_encoder_safetensors(str(enc_path))
        export_benchmark_z_fixtures(best_enc, root)
        print(
            f"PROMOTED Phase 2 weights -> {dec_path} & {enc_path} (val {base_vx}->{final_vx}/{n_val})"
        )
    else:
        cand_dec.unlink(missing_ok=True)
        cand_enc.unlink(missing_ok=True)
        print("Kept existing v1 weights (Phase 2 candidate did not beat baseline on val).")

    summary = {
        "val_size": n_val,
        "baseline_v1_val": {"greedy_exec": round(base_vr, 4), "exact": base_vx},
        "stage1_set_transformer_val": {"greedy_exec": round(s1_vr, 4), "exact": s1_vx},
        "stage2_grpo_val": {"greedy_exec": round(s2_vr, 4), "exact": s2_vx},
        "grpo": grpo_info,
        "promoted": promoted,
    }
    out = root / "benchmarks" / "results" / "phase2_train_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
