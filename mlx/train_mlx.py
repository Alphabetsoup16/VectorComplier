#!/usr/bin/env python3
"""Train SpecEncoder + LatentProgramTransformer jointly on Apple Silicon MLX."""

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
from model import (
    MAX_SEQ_LEN,
    MAX_SPEC_PAIRS,
    PAIR_FEAT_DIM,
    IREncoder,
    LatentProgramTransformer,
    SpecEncoder,
    encode_spec_pairs,
    save_decoder_safetensors,
    save_encoder_safetensors,
)
from oracle_client import repo_root
from vocab import BOS_ID, PAD_ID


def prepare_tensors(rows: list[dict], probe_inputs: dict[str, list[list[int]]]) -> list[dict]:
    prepared = []
    for r in rows:
        np_ = int(r["num_params"])
        ins = probe_inputs[str(np_)]
        outs = r["outputs"]
        pairs = list(zip(ins, outs))
        full_feats, full_mask = encode_spec_pairs(np_, pairs, MAX_SPEC_PAIRS)
        toks = r["tokens"]
        # Input: [BOS, t0, t1, ..., t_{L-2}, PAD...]
        # Target: [t0, t1, ..., t_{L-1}, PAD...]
        L = len(toks)
        inp = [BOS_ID] + toks[:-1] + [PAD_ID] * (MAX_SEQ_LEN - L)
        tgt = toks + [PAD_ID] * (MAX_SEQ_LEN - L)
        prepared.append(
            {
                "num_params": np_,
                "pairs": pairs,
                "full_feats": full_feats,
                "full_mask": full_mask,
                "inp": np.asarray(inp[:MAX_SEQ_LEN], dtype=np.int32),
                "tgt": np.asarray(tgt[:MAX_SEQ_LEN], dtype=np.int32),
                "tokens": toks,
            }
        )
    return prepared


def sample_batch(
    items: list[dict],
    indices: list[int],
    rng: random.Random,
    *,
    random_k: bool,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    B = len(indices)
    feats = np.zeros((B, MAX_SPEC_PAIRS, PAIR_FEAT_DIM), dtype=np.float32)
    masks = np.zeros((B, MAX_SPEC_PAIRS), dtype=np.float32)
    nps = np.zeros((B,), dtype=np.int32)
    inps = np.zeros((B, MAX_SEQ_LEN), dtype=np.int32)
    tgts = np.zeros((B, MAX_SEQ_LEN), dtype=np.int32)

    for b, idx in enumerate(indices):
        it = items[idx]
        np_ = it["num_params"]
        nps[b] = np_
        inps[b] = it["inp"]
        tgts[b] = it["tgt"]
        if random_k and len(it["pairs"]) > 1:
            k = rng.randint(min(4, len(it["pairs"])), len(it["pairs"]))
            sub = rng.sample(it["pairs"], k)
            f, m = encode_spec_pairs(np_, sub, MAX_SPEC_PAIRS)
            feats[b] = f
            masks[b] = m
        else:
            feats[b] = it["full_feats"]
            masks[b] = it["full_mask"]

    return (
        mx.array(feats),
        mx.array(masks),
        mx.array(nps),
        mx.array(inps),
        mx.array(tgts),
    )


def export_benchmark_z_fixtures(encoder: SpecEncoder, root: Path) -> None:
    fixtures_dir = root / "benchmarks" / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("add", "benchmarks/manifests/add.json", 2),
        ("mul", "benchmarks/manifests/mul.json", 2),
        ("max_i32", "benchmarks/manifests/max_i32.json", 2),
        ("abs_i32", "benchmarks/manifests/abs_i32.json", 1),
        ("const42", "benchmarks/manifests/const42.json", 0),
    ]
    for name, manifest_rel, np_ in specs:
        manifest = json.loads((root / manifest_rel).read_text(encoding="utf-8"))
        pairs = [(c["args"], int(c["expect_i32"])) for c in manifest["cases"]]
        f, m = encode_spec_pairs(np_, pairs, MAX_SPEC_PAIRS)
        z = encoder(mx.array(f[None, ...]), mx.array(m[None, ...]), mx.array([np_], dtype=mx.int32))
        mx.eval(z)
        z_list = [round(float(x), 6) for x in z[0].tolist()]
        out_path = fixtures_dir / f"z_{name}.json"
        out_path.write_text(
            json.dumps({"num_params": np_, "z": z_list}, indent=2) + "\n",
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path(__file__).resolve().parent / "data" / "dataset_v1.json"
    )
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--noise-std", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    mx.random.seed(args.seed)
    rng = random.Random(args.seed)

    raw = json.loads(args.dataset.read_text(encoding="utf-8"))
    probe_inputs = raw["probe_inputs"]
    train_items = prepare_tensors([r for r in raw["rows"] if r["split"] == "train"], probe_inputs)
    val_items = prepare_tensors([r for r in raw["rows"] if r["split"] == "val"], probe_inputs)
    print(
        f"Loaded dataset: train={len(train_items)}, val={len(val_items)}, device={mx.default_device()}"
    )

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

        # 1. Program VAE path: IR -> z_prog (+ Gaussian noise) -> IR
        z_prog = model_bundle.ir_enc(tgt, nps)
        z_prog_noisy = z_prog + noise_std * mx.random.normal(z_prog.shape)
        logits_ae = model_bundle.dec.forward_logits(z_prog_noisy, nps, inp)
        ce_ae = (nn.losses.cross_entropy(logits_ae, tgt, reduction="none") * valid).sum() / denom

        # 2. Spec path: I/O pairs -> z_spec -> IR + latent alignment to z_prog
        z_spec = model_bundle.enc(pf, pm, nps)
        z_spec_noisy = z_spec + (0.04 * mx.random.normal(z_spec.shape))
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

    best_val_acc = -1.0
    root = repo_root()
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    dec_path = models_dir / "decoder_v1.safetensors"
    enc_path = models_dir / "spec_encoder_v1.safetensors"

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

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            val_idx = list(range(len(val_items)))
            pf, pm, nps, inp, tgt = sample_batch(val_items, val_idx, rng, random_k=False)
            z_val = encoder(pf, pm, nps)
            logits = decoder.forward_logits(z_val, nps, inp)
            preds = mx.argmax(logits, axis=-1)
            mask = tgt != PAD_ID
            tok_acc = float((mx.sum((preds == tgt) * mask) / mx.maximum(mx.sum(mask), 1)).item())
            # Exact sequence match on teacher-forced tokens
            seq_eq = mx.all((preds == tgt) | (~mask), axis=-1)
            seq_acc = float(mx.mean(seq_eq.astype(mx.float32)).item())
            mx.eval(tok_acc, seq_acc)
            elapsed = time.perf_counter() - t0
            print(
                f"epoch {epoch:02d}/{args.epochs} | train_loss={ep_loss / n_batches:.4f} "
                f"| val_tok_acc={tok_acc:.3f} | val_seq_acc={seq_acc:.3f} | t={elapsed:.1f}s"
            )
            if seq_acc >= best_val_acc:
                best_val_acc = seq_acc
                save_decoder_safetensors(decoder, str(dec_path))
                save_encoder_safetensors(encoder, str(enc_path))

    best_enc = SpecEncoder()
    weights, _ = mx.load(str(enc_path), return_metadata=True)
    best_enc.load_weights(list(weights.items()))
    mx.eval(best_enc.parameters())
    export_benchmark_z_fixtures(best_enc, root)
    print(
        f"Saved {dec_path} ({dec_path.stat().st_size / 1024:.1f} KiB) & {enc_path} (best val_seq_acc={best_val_acc:.3f})"
    )


if __name__ == "__main__":
    main()
