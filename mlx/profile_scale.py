#!/usr/bin/env python3
"""Profile 250k+ corpus MLX training throughput & pure-Rust CPU decode latency across widths/depths."""

from __future__ import annotations

import json
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from model import (
    MAX_SEQ_LEN,
    MAX_SPEC_PAIRS,
    PAIR_FEAT_DIM,
    LatentProgramTransformer,
    SpecEncoderV2,
    encode_spec_pairs,
    save_decoder_safetensors,
)
from oracle_client import OracleClient, repo_root
from vocab import BOS_ID, PAD_ID


def load_corpus_token_rows(
    corpus_dir: Path,
) -> tuple[dict[str, list[list[int]]], list[dict[str, Any]]]:
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    probes: dict[str, list[list[int]]] = manifest["probe_inputs"]
    rows: list[dict[str, Any]] = []
    for shard_name in manifest["shards"]:
        with (corpus_dir / shard_name).open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                toks = r.get("tokens")
                if toks is not None and 2 <= len(toks) <= MAX_SEQ_LEN:
                    rows.append(
                        {
                            "num_params": int(r["num_params"]),
                            "tokens": toks,
                            "outputs": r["outputs"],
                        }
                    )
    return probes, rows


def build_batch(
    rows: list[dict[str, Any]],
    indices: list[int],
    probes: dict[str, list[list[int]]],
    rng: random.Random,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    B = len(indices)
    feats = np.zeros((B, MAX_SPEC_PAIRS, PAIR_FEAT_DIM), dtype=np.float32)
    masks = np.zeros((B, MAX_SPEC_PAIRS), dtype=np.float32)
    nps = np.zeros((B,), dtype=np.int32)
    inps = np.zeros((B, MAX_SEQ_LEN), dtype=np.int32)
    tgts = np.zeros((B, MAX_SEQ_LEN), dtype=np.int32)

    for b, idx in enumerate(indices):
        r = rows[idx]
        np_ = int(r["num_params"])
        nps[b] = np_
        ins = probes[str(np_)]
        outs = r["outputs"]
        pairs = list(zip(ins, outs))
        k = rng.randint(min(6, len(pairs)), len(pairs))
        f, m = encode_spec_pairs(np_, rng.sample(pairs, k), MAX_SPEC_PAIRS)
        feats[b] = f
        masks[b] = m
        toks: list[int] = r["tokens"]
        L = len(toks)
        inp = [BOS_ID] + toks[:-1] + [PAD_ID] * (MAX_SEQ_LEN - L)
        tgt = toks + [PAD_ID] * (MAX_SEQ_LEN - L)
        inps[b] = inp[:MAX_SEQ_LEN]
        tgts[b] = tgt[:MAX_SEQ_LEN]

    return (
        mx.array(feats),
        mx.array(masks),
        mx.array(nps),
        mx.array(inps),
        mx.array(tgts),
    )


def profile_rust_decoder(root: Path, weights_path: Path, iters: int = 64) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "cargo",
            "run",
            "--release",
            "--locked",
            "-p",
            "vc-bridge",
            "--example",
            "bench_decode_scale",
            "--",
            str(weights_path),
            str(iters),
        ],
        cwd=str(root),
        text=True,
        capture_output=True,
        check=True,
    )
    return dict(json.loads(proc.stdout.strip().splitlines()[-1]))


def eval_vectorbench_v1(
    root: Path, enc: SpecEncoderV2, dec: LatentProgramTransformer
) -> dict[str, Any]:
    vb = json.loads(
        (root / "benchmarks" / "vectorbench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    tasks = vb["tasks"]
    eval_items = []
    for t in tasks:
        manifest = json.loads((root / t["manifest"]).read_text(encoding="utf-8"))
        cases = manifest["cases"]
        np_ = len(cases[0]["args"]) if cases else 0
        pairs = [(c["args"], int(c["expect_i32"])) for c in cases]
        f, m = encode_spec_pairs(np_, pairs, MAX_SPEC_PAIRS)
        z = enc(mx.array(f[None, ...]), mx.array(m[None, ...]), mx.array([np_], dtype=mx.int32))
        mx.eval(z)
        toks = dec.decode_batch_masked(z, np_, temperature=0.0)[0]
        eval_items.append({"num_params": np_, "tokens": toks, "cases": cases})

    with OracleClient(root) as oracle:
        out = oracle.eval_tokens_batch(eval_items)
    exact = sum(1 for r in out if float(r["execute_rate"]) >= 1.0)
    mean_rate = float(np.mean([float(r["execute_rate"]) for r in out]))
    return {"exact_1shot": exact, "total": len(tasks), "mean_exec_rate": round(mean_rate, 4)}


def main() -> None:
    root = repo_root()
    corpus_dir = root / "mlx" / "data" / "corpus_250k"
    probes, rows = load_corpus_token_rows(corpus_dir)

    rng = random.Random(42)
    rng.shuffle(rows)
    val_rows = rows[:2000]
    train_rows = rows[2000:]

    class ScaleBundle(nn.Module):
        def __init__(self, e: SpecEncoderV2, d: LatentProgramTransformer) -> None:
            super().__init__()
            self.enc = e
            self.dec = d

    enc = SpecEncoderV2()
    dec = LatentProgramTransformer(d_model=256, n_heads=4, n_layers=4, d_ff=512)
    model_bundle = ScaleBundle(enc, dec)

    def loss_fn(
        feats: mx.array, masks: mx.array, nps: mx.array, inps: mx.array, tgts: mx.array
    ) -> mx.array:
        z = model_bundle.enc(feats, masks, nps)
        logits = model_bundle.dec.forward_logits(z, nps, inps)
        ce = nn.losses.cross_entropy(logits, tgts, reduction="none")
        valid = (tgts != PAD_ID).astype(mx.float32)
        return (ce * valid).sum() / mx.maximum(valid.sum(), 1.0)

    vg = nn.value_and_grad(model_bundle, loss_fn)
    steps = 1200
    lr_sched = optim.cosine_decay(1e-3, steps, end=1e-4)
    optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)

    batch_size = 128
    train_indices = list(range(len(train_rows)))

    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        b_idx = [train_indices[rng.randrange(len(train_indices))] for _ in range(batch_size)]
        feats, masks, nps, inps, tgts = build_batch(train_rows, b_idx, probes, rng)
        loss, grads = vg(feats, masks, nps, inps, tgts)
        optimizer.update(model_bundle, grads)
        mx.eval(loss, model_bundle.parameters(), optimizer.state)
        losses.append(float(loss.item()))
        if step % 200 == 0 or step == 1:
            print(f"step {step:3d}/{steps}: train_loss={losses[-1]:.4f}")
    train_secs = time.perf_counter() - t0
    examples_per_sec = (steps * batch_size) / max(train_secs, 1e-6)

    # Validation cross-entropy on 512 unseen rows from 250k corpus
    v_idx = list(range(min(512, len(val_rows))))
    vf, vm, vnp, vin, vtgt = build_batch(val_rows, v_idx, probes, rng)
    val_loss = float(loss_fn(vf, vm, vnp, vin, vtgt).item())
    vb1_1shot = eval_vectorbench_v1(root, enc, dec)

    # Profile pure-Rust CPU decode latency across 3 model scales + shipped decoder_v1
    # First trigger release build once so compile time isn't inside timing loop
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "-p",
            "vc-bridge",
            "--example",
            "bench_decode_scale",
        ],
        cwd=str(root),
        check=True,
    )

    rust_profiles: list[dict[str, Any]] = []
    v1_res = profile_rust_decoder(root, root / "models" / "decoder_v1.safetensors", iters=64)
    v1_res["path"] = "models/decoder_v1.safetensors"
    rust_profiles.append(v1_res)
    scale_configs = [
        (128, 4, 2, 256),
        (256, 4, 4, 512),
        (384, 6, 6, 768),
    ]
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_dir = Path(tmpd)
        for d_model, n_heads, n_layers, d_ff in scale_configs:
            probe_dec = LatentProgramTransformer(
                d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff
            )
            mx.eval(probe_dec.parameters())
            w_path = tmp_dir / f"dec_d{d_model}_l{n_layers}.safetensors"
            save_decoder_safetensors(probe_dec, str(w_path))
            res = profile_rust_decoder(root, w_path, iters=64)
            res["path"] = f"synthetic/dec_d{d_model}_l{n_layers}.safetensors"
            rust_profiles.append(res)

    corpus_stats = json.loads(
        (root / "benchmarks" / "results" / "corpus_250k_stats.json").read_text(encoding="utf-8")
    )
    out_report = {
        "schema_version": 1,
        "corpus": corpus_stats,
        "mlx_training_scale": {
            "token_rows_available": len(rows),
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "steps": steps,
            "batch_size": batch_size,
            "decoder_config": {"d_model": 256, "n_heads": 4, "n_layers": 4, "d_ff": 512},
            "initial_loss": round(losses[0], 4),
            "final_loss": round(losses[-1], 4),
            "val_loss": round(val_loss, 4),
            "train_secs": round(train_secs, 3),
            "examples_per_sec": round(examples_per_sec, 1),
            "vectorbench_v1_1shot": vb1_1shot,
        },
        "rust_cpu_decode_latency_profile": rust_profiles,
    }
    out_path = root / "benchmarks" / "results" / "scale_profile_250k.json"
    out_path.write_text(json.dumps(out_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out_report, indent=2))


if __name__ == "__main__":
    main()
