#!/usr/bin/env python3
"""Train `spec_encoder_v2` + `decoder_v2` via Canonicalized Multi-Probe SFT + PPO-GRPO RLVR.

Fixes both failure modes of naive raw-corpus training:
1. Every candidate program from `mlx/data/corpus_250k/` (`num_params <= 2`, `2 <= len <= 11`)
   is `egg`-canonicalized via `OracleClient.canonicalize_tokens_batch` and verified under
   `StackMaskState(num_params, MAX_SEQ_LEN=16)` before entering SFT or RLVR.
2. Multi-probe random I/O augmentation (`std` + 2 diverse probe tables across `[-64, 64]` and
   small edge cases) prevents `SpecEncoderV2` from memorizing fixed probe coordinates.
3. Warm-starts from `spec_encoder_v1.safetensors` & `decoder_v1.safetensors`, runs 3-stage
   curriculum SFT (`ce_spec`), then runs stabilized PPO-clipped GRPO with a strict combined
   validation gate before promoting RLVR weights.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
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
    load_decoder_safetensors,
    load_encoder_safetensors,
    save_decoder_safetensors,
    save_encoder_safetensors,
)
from oracle_client import OracleClient, repo_root
from vocab import BOS_ID, PAD_ID, VOCAB_NAMES, VOCAB_SIZE, StackMaskState


def tokens_to_names(tokens: list[int]) -> list[str]:
    return [VOCAB_NAMES[t] for t in tokens if 0 <= t < len(VOCAB_NAMES)]


def passes_stack_mask_v16(tokens: list[int], num_params: int) -> bool:
    if not (2 <= len(tokens) <= MAX_SEQ_LEN):
        return False
    st = StackMaskState(num_params, MAX_SEQ_LEN)
    for tok in tokens:
        if st.is_finished():
            return False
        vm = st.valid_mask()
        if not (0 <= tok < VOCAB_SIZE) or not vm[tok]:
            return False
        st.step(tok)
    return st.is_finished()


def _clip_grad_norm(grads: Any, max_norm: float) -> Any:
    sq_sum = 0.0

    def _accum(g: Any) -> Any:
        nonlocal sq_sum
        if isinstance(g, dict):
            return {k: _accum(v) for k, v in g.items()}
        if isinstance(g, list):
            return [_accum(v) for v in g]
        if isinstance(g, mx.array):
            sq_sum += float(mx.sum(g * g).item())
        return g

    _accum(grads)
    norm = float(np.sqrt(sq_sum))
    if norm <= max_norm or norm <= 0.0:
        return grads
    scale = max_norm / (norm + 1e-8)

    def _scale(g: Any) -> Any:
        if isinstance(g, dict):
            return {k: _scale(v) for k, v in g.items()}
        if isinstance(g, list):
            return [_scale(v) for v in g]
        if isinstance(g, mx.array):
            return g * scale
        return g

    return _scale(grads)


def _compute_masked_token_logprobs(
    decoder: LatentProgramTransformer,
    z: mx.array,
    num_params: mx.array,
    inp_tokens: mx.array,
    tgt_tokens: mx.array,
    valid_mask: mx.array,
    grammar_masks: mx.array,
) -> mx.array:
    logits = decoder.forward_logits(z, num_params, inp_tokens) + grammar_masks
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    selected = mx.take_along_axis(log_probs, tgt_tokens[:, :, None], axis=-1)[:, :, 0]
    return selected * valid_mask


def _build_rollout_tensors(
    seqs: list[list[int]], num_params: int
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    n = len(seqs)
    max_l = max(len(s) for s in seqs)
    inp = np.full((n, max_l), PAD_ID, dtype=np.int32)
    tgt = np.full((n, max_l), PAD_ID, dtype=np.int32)
    vmask = np.zeros((n, max_l), dtype=np.float32)
    gmask = np.zeros((n, max_l, VOCAB_SIZE), dtype=np.float32)

    for b, seq in enumerate(seqs):
        st = StackMaskState(num_params, MAX_SEQ_LEN)
        for t_idx, tok in enumerate(seq):
            inp[b, t_idx] = BOS_ID if t_idx == 0 else seq[t_idx - 1]
            tgt[b, t_idx] = tok
            vmask[b, t_idx] = 1.0
            row_mask = st.valid_mask()
            for v in range(VOCAB_SIZE):
                gmask[b, t_idx, v] = 0.0 if row_mask[v] else -1e9
            if not st.is_finished():
                st.step(tok)

    return mx.array(inp), mx.array(tgt), mx.array(vmask), mx.array(gmask)


def _make_extra_probe_tables(seed: int = 1337) -> list[dict[str, list[list[int]]]]:
    rng = random.Random(seed)
    edge1 = [0, 1, -1, 2, -2, 3, -5, 10, 40, -10, 7, -7, 16, -16, 42, -64]
    edge2_a = [1, 40, -1, 0, -5, 7, 12, -13, 3, 8, -2, 19, -31, 64, -64, 5]
    edge2_b = [2, 2, 1, 0, 5, -3, 12, 9, -4, 7, 11, -6, 15, -1, 42, -32]

    def _table(variant: int) -> dict[str, list[list[int]]]:
        p1: list[list[int]] = []
        p2: list[list[int]] = []
        for i in range(MAX_SPEC_PAIRS):
            if variant == 0 and i < len(edge1):
                p1.append([edge1[i]])
            else:
                p1.append([rng.randint(-64, 64)])
            if variant == 0 and i < len(edge2_a):
                p2.append([edge2_a[i], edge2_b[i]])
            else:
                p2.append([rng.randint(-64, 64), rng.randint(-64, 64)])
        return {"0": [[] for _ in range(MAX_SPEC_PAIRS)], "1": p1, "2": p2}

    return [_table(0), _table(1)]


def _heldout_signatures(
    root: Path,
    probe_inputs: dict[str, list[list[int]]],
    ds_val_rows: list[dict[str, Any]],
    ds_test_rows: list[dict[str, Any]],
    oracle: OracleClient,
) -> set[tuple[int, tuple[int, ...]]]:
    sigs: set[tuple[int, tuple[int, ...]]] = set()
    for r in (*ds_val_rows, *ds_test_rows):
        np_ = int(r["num_params"])
        sigs.add((np_, tuple(int(y) for y in r["outputs"])))

    vb = json.loads((root / "benchmarks" / "vectorbench_v1" / "suite.json").read_text("utf-8"))
    for t in vb["tasks"]:
        prog_path = root / t["program_glob"]
        if not prog_path.is_file():
            continue
        mod = json.loads(prog_path.read_text("utf-8"))
        np_ = len(mod["func"]["sig"]["params"])
        ins = probe_inputs[str(np_)]
        res = oracle.eval_ir(mod, inputs=ins)
        outs = tuple(int(y) for y in res["outputs"] if y is not None)
        if len(outs) == len(ins):
            sigs.add((np_, outs))
    return sigs


def _batch_eval_outputs(
    tokens_and_inputs: list[tuple[int, list[int], list[list[int]]]],
    oracle: OracleClient,
    chunk_size: int = 500,
) -> list[list[int] | None]:
    out: list[list[int] | None] = []
    for start in range(0, len(tokens_and_inputs), chunk_size):
        chunk = tokens_and_inputs[start : start + chunk_size]
        items = [{"num_params": np_, "tokens": toks, "inputs": ins} for np_, toks, ins in chunk]
        res = oracle.eval_tokens_batch(items)
        for r in res:
            raw_outs = r.get("outputs", [])
            if (
                not r.get("validate_ok")
                or not r.get("compile_ok")
                or any(v is None for v in raw_outs)
            ):
                out.append(None)
            else:
                out.append([int(v) for v in raw_outs])
    return out


def prepare_datasets(
    root: Path,
    seed: int = 42,
    corpus_val_size: int = 500,
) -> tuple[
    dict[str, list[list[int]]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, int],
]:
    ds_raw = json.loads((root / "mlx" / "data" / "dataset_v2.json").read_text("utf-8"))
    probes: dict[str, list[list[int]]] = ds_raw["probe_inputs"]
    ds_train = [r for r in ds_raw["rows"] if r["split"] == "train" and int(r["num_params"]) <= 2]
    ds_val = [r for r in ds_raw["rows"] if r["split"] == "val" and int(r["num_params"]) <= 2]
    ds_test = [r for r in ds_raw["rows"] if r["split"] == "test" and int(r["num_params"]) <= 2]

    corpus_dir = root / "mlx" / "data" / "corpus_250k"
    c_manifest = json.loads((corpus_dir / "manifest.json").read_text("utf-8"))

    raw_candidates: list[tuple[int, list[int], list[int]]] = []
    for shard_name in c_manifest["shards"]:
        with (corpus_dir / shard_name).open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                toks = r.get("tokens")
                np_ = int(r["num_params"])
                if toks is None or np_ > 2 or not (2 <= len(toks) <= 11):
                    continue
                raw_candidates.append((np_, [int(t) for t in toks], [int(y) for y in r["outputs"]]))

    extra_probes = _make_extra_probe_tables(seed + 100)

    with OracleClient(root) as oracle:
        heldout_sigs = _heldout_signatures(root, probes, ds_val, ds_test, oracle)

        # Canonicalize all raw corpus candidates in batches of 500
        dedup_corpus: dict[tuple[int, tuple[int, ...]], tuple[int, list[int]]] = {}
        mask_rejected = 0
        for start in range(0, len(raw_candidates), 500):
            chunk = raw_candidates[start : start + 500]
            c_res = oracle.canonicalize_tokens_batch(
                [{"num_params": np_, "tokens": toks} for np_, toks, _ in chunk]
            )
            for (np_, _orig_toks, _orig_outs), cr in zip(chunk, c_res):
                if not cr.get("ok"):
                    continue
                canon_toks = [int(t) for t in cr["tokens"]]
                if not passes_stack_mask_v16(canon_toks, np_):
                    mask_rejected += 1
                    continue
                key = (np_, tuple(canon_toks))
                if key not in dedup_corpus:
                    dedup_corpus[key] = (np_, canon_toks)

        corpus_unique = list(dedup_corpus.values())
        std_outs = _batch_eval_outputs(
            [(np_, toks, probes[str(np_)]) for np_, toks in corpus_unique], oracle
        )

        excluded_heldout = 0
        corpus_clean: list[dict[str, Any]] = []
        seen_train_keys: set[tuple[int, tuple[int, ...]]] = set()

        for (np_, toks), outs in zip(corpus_unique, std_outs):
            if outs is None:
                continue
            sig = (np_, tuple(outs))
            if sig in heldout_sigs:
                excluded_heldout += 1
                continue
            seen_train_keys.add((np_, tuple(toks)))
            corpus_clean.append({"num_params": np_, "tokens": toks, "outputs": outs})

        rng = random.Random(seed)
        rng.shuffle(corpus_clean)
        corpus_val_raw = corpus_clean[:corpus_val_size]
        corpus_train_raw = corpus_clean[corpus_val_size:]

        # Merge dataset_v2 train rows (checking StackMaskState & heldout dedup)
        merged_train_raw: list[dict[str, Any]] = list(corpus_train_raw)
        ds_added = 0
        for r in ds_train:
            np_ = int(r["num_params"])
            toks = [int(t) for t in r["tokens"]]
            if not passes_stack_mask_v16(toks, np_):
                continue
            key = (np_, tuple(toks))
            if key in seen_train_keys:
                continue
            seen_train_keys.add(key)
            merged_train_raw.append(
                {"num_params": np_, "tokens": toks, "outputs": [int(y) for y in r["outputs"]]}
            )
            ds_added += 1

        # Compute 2 extra random probe views on merged training set
        extra_views_outs: list[list[list[int] | None]] = [
            _batch_eval_outputs(
                [
                    (r["num_params"], r["tokens"], pt[str(r["num_params"])])
                    for r in merged_train_raw
                ],
                oracle,
            )
            for pt in extra_probes
        ]

    def _pack_row(
        np_: int,
        toks: list[int],
        std_o: list[int],
        alt_views: list[list[tuple[list[int], int]]] | None = None,
    ) -> dict[str, Any]:
        std_pairs = list(zip(probes[str(np_)], std_o))
        full_f, full_m = encode_spec_pairs(np_, std_pairs, MAX_SPEC_PAIRS)
        L = len(toks)
        inp = [BOS_ID] + toks[:-1] + [PAD_ID] * (MAX_SEQ_LEN - L)
        tgt = toks + [PAD_ID] * (MAX_SEQ_LEN - L)
        views = [std_pairs]
        if alt_views:
            views.extend(alt_views)
        return {
            "num_params": np_,
            "len": L,
            "tokens": toks,
            "outputs": std_o,
            "views": views,
            "full_feats": full_f,
            "full_mask": full_m,
            "inp": np.asarray(inp[:MAX_SEQ_LEN], dtype=np.int32),
            "tgt": np.asarray(tgt[:MAX_SEQ_LEN], dtype=np.int32),
        }

    train_rows: list[dict[str, Any]] = []
    for i, r in enumerate(merged_train_raw):
        np_ = r["num_params"]
        alts: list[list[tuple[list[int], int]]] = []
        for v_idx, outs_list in enumerate(extra_views_outs):
            vo = outs_list[i]
            if vo is not None:
                alts.append(list(zip(extra_probes[v_idx][str(np_)], vo)))
        train_rows.append(_pack_row(np_, r["tokens"], r["outputs"], alts))

    corpus_val = [_pack_row(r["num_params"], r["tokens"], r["outputs"]) for r in corpus_val_raw]
    ds_val_packed = [
        _pack_row(
            int(r["num_params"]), [int(t) for t in r["tokens"]], [int(y) for y in r["outputs"]]
        )
        for r in ds_val
        if passes_stack_mask_v16([int(t) for t in r["tokens"]], int(r["num_params"]))
    ]
    ds_test_packed = [
        _pack_row(
            int(r["num_params"]), [int(t) for t in r["tokens"]], [int(y) for y in r["outputs"]]
        )
        for r in ds_test
        if passes_stack_mask_v16([int(t) for t in r["tokens"]], int(r["num_params"]))
    ]

    stats = {
        "raw_corpus_candidates": len(raw_candidates),
        "canonical_corpus_unique": len(corpus_unique),
        "mask_rejected": mask_rejected,
        "excluded_heldout": excluded_heldout,
        "corpus_train": len(corpus_train_raw),
        "dataset_v2_train_added": ds_added,
        "total_train": len(train_rows),
        "corpus_val": len(corpus_val),
        "dataset_v2_val": len(ds_val_packed),
        "dataset_v2_test": len(ds_test_packed),
    }
    return probes, train_rows, corpus_val, ds_val_packed, ds_test_packed, stats


def build_sft_batch(
    rows: list[dict[str, Any]],
    indices: list[int],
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
        np_ = r["num_params"]
        nps[b] = np_
        inps[b] = r["inp"]
        tgts[b] = r["tgt"]
        views = r["views"]
        pairs = views[rng.randrange(len(views))]
        min_k = 1 if np_ == 0 else min(3, len(pairs))
        k = rng.randint(min_k, len(pairs))
        sub = rng.sample(pairs, k)
        f, m = encode_spec_pairs(np_, sub, MAX_SPEC_PAIRS)
        feats[b] = f
        masks[b] = m

    return (
        mx.array(feats),
        mx.array(masks),
        mx.array(nps),
        mx.array(inps),
        mx.array(tgts),
    )


def evaluate_rows(
    decoder: LatentProgramTransformer,
    encoder: SpecEncoderV2,
    rows: list[dict[str, Any]],
    probes: dict[str, list[list[int]]],
    oracle: OracleClient,
    *,
    max_rows: int = 500,
    smc_k: int = 8,
) -> dict[str, Any]:
    subset = rows[:max_rows]
    greedy_exact = 0
    smc_exact = 0
    rates: list[float] = []
    bs = 64
    for start in range(0, len(subset), bs):
        chunk = subset[start : start + bs]
        feats = np.stack([r["full_feats"] for r in chunk], axis=0)
        masks = np.stack([r["full_mask"] for r in chunk], axis=0)
        nps = np.asarray([r["num_params"] for r in chunk], dtype=np.int32)
        z_arr = encoder(mx.array(feats), mx.array(masks), mx.array(nps))
        mx.eval(z_arr)

        greedy_items = []
        for i, r in enumerate(chunk):
            np_ = r["num_params"]
            toks = decoder.decode_batch_masked(z_arr[i : i + 1], np_, temperature=0.0)[0]
            cases = [
                {"args": a, "expect_i32": int(y)} for a, y in zip(probes[str(np_)], r["outputs"])
            ]
            greedy_items.append({"num_params": np_, "tokens": toks, "cases": cases})

        g_res = oracle.eval_tokens_batch(greedy_items)
        for i, (r, res) in enumerate(zip(chunk, g_res)):
            rate = float(res["execute_rate"])
            rates.append(rate)
            if rate >= 1.0:
                greedy_exact += 1
                smc_exact += 1
            elif smc_k > 0:
                np_ = r["num_params"]
                particles = decoder.decode_smc_masked(
                    z_arr[i : i + 1],
                    np_,
                    num_particles=smc_k,
                    temperature=0.8,
                    seed=100 + start + i,
                )
                cases = greedy_items[i]["cases"]
                p_items = [
                    {"num_params": np_, "tokens": p_toks, "cases": cases}
                    for p_toks, _w in particles[:smc_k]
                ]
                p_res = oracle.eval_tokens_batch(p_items)
                if any(float(pr["execute_rate"]) >= 1.0 for pr in p_res):
                    smc_exact += 1

    n = max(1, len(subset))
    return {
        "programs": len(subset),
        "greedy_exact": greedy_exact,
        "greedy_exact_rate": round(greedy_exact / n, 4),
        "mean_execute_rate": round(sum(rates) / n, 4),
        f"smc_top{smc_k}_exact": smc_exact,
        f"smc_top{smc_k}_rate": round(smc_exact / n, 4),
    }


def evaluate_vectorbench_v1(
    root: Path,
    decoder: LatentProgramTransformer,
    encoder: SpecEncoderV2,
    oracle: OracleClient,
    *,
    smc_k: int = 8,
) -> dict[str, Any]:
    vb = json.loads((root / "benchmarks" / "vectorbench_v1" / "suite.json").read_text("utf-8"))
    tasks = vb["tasks"]
    greedy_exact = 0
    smc_exact = 0
    rates: list[float] = []
    per_task: list[dict[str, Any]] = []

    for idx, t in enumerate(tasks):
        manifest = json.loads((root / t["manifest"]).read_text("utf-8"))
        cases = manifest["cases"]
        np_ = len(cases[0]["args"]) if cases else 0
        pairs = [(c["args"], int(c["expect_i32"])) for c in cases]
        f, m = encode_spec_pairs(np_, pairs, MAX_SPEC_PAIRS)
        z = encoder(mx.array(f[None, ...]), mx.array(m[None, ...]), mx.array([np_], dtype=mx.int32))
        mx.eval(z)

        g_toks = decoder.decode_batch_masked(z, np_, temperature=0.0)[0]
        g_res = oracle.eval_tokens_batch([{"num_params": np_, "tokens": g_toks, "cases": cases}])[0]
        g_rate = float(g_res["execute_rate"])
        rates.append(g_rate)
        g_ok = g_rate >= 1.0
        if g_ok:
            greedy_exact += 1

        s_ok = g_ok
        if not g_ok and smc_k > 0:
            particles = decoder.decode_smc_masked(
                z, np_, num_particles=smc_k, temperature=0.8, seed=700 + idx
            )
            p_res = oracle.eval_tokens_batch(
                [{"num_params": np_, "tokens": pt, "cases": cases} for pt, _ in particles[:smc_k]]
            )
            s_ok = any(float(pr["execute_rate"]) >= 1.0 for pr in p_res)
        if s_ok:
            smc_exact += 1

        per_task.append(
            {
                "task_id": t["task_id"],
                "greedy_ok": g_ok,
                "greedy_rate": round(g_rate, 4),
                f"smc_top{smc_k}_ok": s_ok,
                "greedy_tokens": tokens_to_names(g_toks),
            }
        )

    return {
        "tasks_total": len(tasks),
        "greedy_exact": greedy_exact,
        "mean_greedy_rate": round(sum(rates) / max(1, len(tasks)), 4),
        f"smc_top{smc_k}_exact": smc_exact,
        "per_task": per_task,
    }


def check_rust_parity(
    root: Path,
    dec_path: Path,
    enc_path: Path,
    decoder: LatentProgramTransformer,
    encoder: SpecEncoderV2,
) -> dict[str, Any]:
    """Verify MLX vs pure-Rust `manifold synth` parity on v2 checkpoints."""
    manifest = json.loads((root / "benchmarks" / "manifests" / "add.json").read_text("utf-8"))
    cases = manifest["cases"]
    pairs = [(c["args"], int(c["expect_i32"])) for c in cases]
    f, m = encode_spec_pairs(2, pairs, MAX_SPEC_PAIRS)
    z = encoder(mx.array(f[None, ...]), mx.array(m[None, ...]), mx.array([2], dtype=mx.int32))
    mx.eval(z)
    mlx_toks = tokens_to_names(decoder.decode_batch_masked(z, 2, temperature=0.0)[0])

    bin_path = root / "target" / "release" / "manifold"
    cmd = (
        [str(bin_path)]
        if bin_path.is_file()
        else ["cargo", "run", "--locked", "-p", "vc-manifold", "--quiet", "--"]
    )
    proc = subprocess.run(
        [
            *cmd,
            "--weights",
            str(dec_path),
            "--encoder",
            str(enc_path),
            "run",
            "--ir",
            str(root / "benchmarks" / "programs" / "add.vcir"),
            "--args",
            "40,2",
            "--expect",
            "42",
            "--json",
        ],
        cwd=str(root),
        text=True,
        capture_output=True,
        check=True,
    )
    verified = json.loads(proc.stdout)
    synth_proc = subprocess.run(
        [
            *cmd,
            "--weights",
            str(dec_path),
            "--encoder",
            str(enc_path),
            "synth",
            "--io",
            "1,2->3; 40,2->42; -1,1->0; -7,12->5",
            "--json",
        ],
        cwd=str(root),
        text=True,
        capture_output=True,
        check=True,
    )
    synth_res = json.loads(synth_proc.stdout)
    return {
        "rust_verify_ok": bool(verified.get("ok")),
        "rust_synth_ok": bool(synth_res.get("ok")),
        "rust_synth_strategy": synth_res.get("link_strategy"),
        "mlx_add_greedy_tokens": mlx_toks,
        "z_dim": int(z.shape[-1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate existing models/spec_encoder_v2.safetensors + decoder_v2.safetensors vs v1",
    )
    cli_args = parser.parse_args()

    root = repo_root()
    mx.random.seed(42)
    rng = random.Random(42)
    np_rng = np.random.default_rng(42)
    models_dir = root / "models"
    dec_v2_path = models_dir / "decoder_v2.safetensors"
    enc_v2_path = models_dir / "spec_encoder_v2.safetensors"

    print("==> Canonicalizing corpus_250k + merging dataset_v2 + generating multi-probe views...")
    t0 = time.perf_counter()
    probes, train_rows, corpus_val, ds_val, ds_test, ds_stats = prepare_datasets(
        root, seed=42, corpus_val_size=500
    )
    print(
        f"Dataset ready in {time.perf_counter() - t0:.2f}s (device={mx.default_device()}): {ds_stats}"
    )

    if cli_args.eval_only:
        encoder = load_encoder_safetensors(str(enc_v2_path))
        assert isinstance(encoder, SpecEncoderV2)
        final_decoder = load_decoder_safetensors(str(dec_v2_path))
        v1_dec = load_decoder_safetensors(str(models_dir / "decoder_v1.safetensors"))
        v1_enc = load_encoder_safetensors(str(models_dir / "spec_encoder_v1.safetensors"))
        assert isinstance(v1_enc, SpecEncoderV2)
        with OracleClient(root) as oracle:
            final_cval = evaluate_rows(
                final_decoder, encoder, corpus_val, probes, oracle, max_rows=500, smc_k=8
            )
            final_dstest = evaluate_rows(
                final_decoder, encoder, ds_test, probes, oracle, max_rows=500, smc_k=8
            )
            final_vb1 = evaluate_vectorbench_v1(root, final_decoder, encoder, oracle, smc_k=8)
            v1_cval = evaluate_rows(
                v1_dec, v1_enc, corpus_val, probes, oracle, max_rows=500, smc_k=8
            )
            v1_dstest = evaluate_rows(
                v1_dec, v1_enc, ds_test, probes, oracle, max_rows=500, smc_k=8
            )
            v1_vb1 = evaluate_vectorbench_v1(root, v1_dec, v1_enc, oracle, smc_k=8)
        parity = check_rust_parity(root, dec_v2_path, enc_v2_path, final_decoder, encoder)
        report = {
            "schema_version": 1,
            "mode": "eval_only_on_trained_v2",
            "dataset": ds_stats,
            "architecture": {
                "encoder": "SpecEncoderV2",
                "decoder": "LatentProgramTransformer",
                "d_model": 128,
                "n_heads": 4,
                "n_layers": 4,
                "d_ff": 256,
                "decoder_bytes": dec_v2_path.stat().st_size,
                "encoder_bytes": enc_v2_path.stat().st_size,
            },
            "eval_comparison": {
                "v1_corpus_val": v1_cval,
                "v2_corpus_val": final_cval,
                "v1_dataset_v2_test": v1_dstest,
                "v2_dataset_v2_test": final_dstest,
                "v1_vectorbench_v1": {k: v for k, v in v1_vb1.items() if k != "per_task"},
                "v2_vectorbench_v1": final_vb1,
            },
            "rust_parity": parity,
        }
        out_path = root / "benchmarks" / "results" / "decoder_v2_results.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("Saved", out_path)
        print(json.dumps(report["eval_comparison"], indent=2))
        print("rust_parity:", json.dumps(parity, indent=2))
        return

    short_idx = [i for i, r in enumerate(train_rows) if r["len"] <= 7]
    med_idx = [i for i, r in enumerate(train_rows) if r["len"] <= 9]
    all_idx = list(range(len(train_rows)))

    # Warm-start SpecEncoderV2 + LatentProgramTransformer from v1 checkpoints
    encoder = load_encoder_safetensors(str(models_dir / "spec_encoder_v1.safetensors"))
    assert isinstance(encoder, SpecEncoderV2)
    decoder = load_decoder_safetensors(str(models_dir / "decoder_v1.safetensors"))

    class JointV2(nn.Module):
        def __init__(self, enc: SpecEncoderV2, dec: LatentProgramTransformer) -> None:
            super().__init__()
            self.enc = enc
            self.dec = dec

    bundle = JointV2(encoder, decoder)

    def sft_loss_fn(
        model_bundle: JointV2,
        pf: mx.array,
        pm: mx.array,
        nps: mx.array,
        inp: mx.array,
        tgt: mx.array,
    ) -> mx.array:
        valid = (tgt != PAD_ID).astype(mx.float32)
        denom = mx.maximum(valid.sum(), 1.0)
        z_spec = model_bundle.enc(pf, pm, nps)
        z_noisy = z_spec + 0.02 * mx.random.normal(z_spec.shape)
        logits = model_bundle.dec.forward_logits(z_noisy, nps, inp)
        return (nn.losses.cross_entropy(logits, tgt, reduction="none") * valid).sum() / denom

    stages = [
        ("Stage 1a (len<=7)", short_idx, 1200),
        ("Stage 1b (len<=9)", med_idx, 1300),
        ("Stage 1c (len<=16)", all_idx, 1500),
    ]
    total_sft_steps = sum(s for _, _, s in stages)
    batch_size = 256
    lr_sched = optim.cosine_decay(8e-4, total_sft_steps, end=5e-5)
    optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)
    sft_vg = nn.value_and_grad(bundle, sft_loss_fn)

    t_sft0 = time.perf_counter()
    global_step = 0
    sft_history: list[dict[str, float]] = []
    for stage_name, pool_idx, steps in stages:
        print(f"==> {stage_name}: {steps} steps (pool={len(pool_idx)})")
        for st in range(1, steps + 1):
            b_idx = [pool_idx[rng.randrange(len(pool_idx))] for _ in range(batch_size)]
            pf, pm, nps, inp, tgt = build_sft_batch(train_rows, b_idx, rng)
            loss, grads = sft_vg(bundle, pf, pm, nps, inp, tgt)
            grads = _clip_grad_norm(grads, 1.0)
            optimizer.update(bundle, grads)
            mx.eval(bundle.parameters(), optimizer.state, loss)
            global_step += 1
            if st % 400 == 0 or st == 1 or st == steps:
                lv = float(loss.item())
                sft_history.append({"step": float(global_step), "loss": round(lv, 4)})
                print(f"  step {st:4d}/{steps} (global {global_step:4d}): ce_loss={lv:.4f}")
    sft_secs = round(time.perf_counter() - t_sft0, 2)

    dec_v2_path = models_dir / "decoder_v2.safetensors"
    enc_v2_path = models_dir / "spec_encoder_v2.safetensors"
    save_encoder_safetensors(encoder, str(enc_v2_path))
    save_decoder_safetensors(decoder, str(dec_v2_path))

    # Stage 2: Stabilized PPO-Clipped GRPO RLVR with frozen SpecEncoderV2 & ref_decoder
    print("==> Stage 2: PPO-Clipped GRPO RLVR (frozen SpecEncoderV2 + OracleClient)...")
    encoder.freeze()
    ref_decoder = load_decoder_safetensors(str(dec_v2_path))
    ref_decoder.freeze()

    train_by_arity: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    enc_bs = 128
    for start in range(0, len(train_rows), enc_bs):
        chunk = train_rows[start : start + enc_bs]
        feats = np.stack([r["full_feats"] for r in chunk], axis=0)
        masks = np.stack([r["full_mask"] for r in chunk], axis=0)
        nps = np.asarray([r["num_params"] for r in chunk], dtype=np.int32)
        z_b = encoder(mx.array(feats), mx.array(masks), mx.array(nps))
        mx.eval(z_b)
        for i, r in enumerate(chunk):
            np_ = r["num_params"]
            cases = [
                {"args": a, "expect_i32": int(y)} for a, y in zip(probes[str(np_)], r["outputs"])
            ]
            train_by_arity[np_].append({"tokens": r["tokens"], "cases": cases, "z": z_b[i]})

    with OracleClient(root) as oracle:
        pre_cval = evaluate_rows(
            decoder, encoder, corpus_val, probes, oracle, max_rows=500, smc_k=8
        )
        pre_dsval = evaluate_rows(decoder, encoder, ds_val, probes, oracle, max_rows=500, smc_k=8)
        pre_dstest = evaluate_rows(decoder, encoder, ds_test, probes, oracle, max_rows=500, smc_k=8)
        pre_vb1 = evaluate_vectorbench_v1(root, decoder, encoder, oracle, smc_k=8)
        print(
            f"Pre-RLVR corpus_val={pre_cval['greedy_exact_rate']} (smc8={pre_cval['smc_top8_rate']}) "
            f"| ds_val={pre_dsval['greedy_exact_rate']} | vb1={pre_vb1['greedy_exact']}/10 (smc8={pre_vb1['smc_top8_exact']}/10)"
        )

        clip_eps = 0.15
        kl_beta = 0.10
        sft_anchor = 0.25
        rl_lr = 3e-5
        rl_opt = optim.AdamW(learning_rate=rl_lr, weight_decay=1e-4)

        def ppo_loss_fn(
            dec: LatentProgramTransformer,
            z_arr: mx.array,
            np_arr: mx.array,
            inp: mx.array,
            tgt: mx.array,
            vmask: mx.array,
            gmask: mx.array,
            old_lp: mx.array,
            ref_lp: mx.array,
            adv_arr: mx.array,
            sft_z: mx.array,
            sft_np: mx.array,
            sft_inp: mx.array,
            sft_tgt: mx.array,
            sft_vmask: mx.array,
            sft_gmask: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
            new_lp = _compute_masked_token_logprobs(dec, z_arr, np_arr, inp, tgt, vmask, gmask)
            log_ratio = mx.clip(new_lp - old_lp, -5.0, 5.0)
            ratio = mx.exp(log_ratio)
            clipped_ratio = mx.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            adv_2d = adv_arr[:, None]
            policy_loss = -mx.sum(
                mx.minimum(ratio * adv_2d, clipped_ratio * adv_2d) * vmask
            ) / mx.maximum(mx.sum(vmask), 1.0)
            log_r_ref = mx.clip(ref_lp - new_lp, -6.0, 6.0)
            kl_loss = mx.sum((mx.exp(log_r_ref) - log_r_ref - 1.0) * vmask) / mx.maximum(
                mx.sum(vmask), 1.0
            )
            sft_lp = _compute_masked_token_logprobs(
                dec, sft_z, sft_np, sft_inp, sft_tgt, sft_vmask, sft_gmask
            )
            sft_ce = -mx.sum(sft_lp) / mx.maximum(mx.sum(sft_vmask), 1.0)
            return policy_loss + kl_beta * kl_loss + sft_anchor * sft_ce, (policy_loss, kl_loss)

        rl_vg = nn.value_and_grad(decoder, ppo_loss_fn)
        t_rl0 = time.perf_counter()
        rl_steps = 120
        tasks_per_step = 16
        group_size = 4
        valid_arities = [1, 2, 2, 0] if len(train_by_arity[0]) >= tasks_per_step else [1, 2]
        rl_updates = 0
        rl_history: list[dict[str, float]] = []

        for step in range(rl_steps):
            np_ = valid_arities[step % len(valid_arities)]
            pool = train_by_arity[np_]
            chosen_idx = np_rng.choice(len(pool), size=tasks_per_step, replace=False)

            all_seqs: list[list[int]] = []
            all_z: list[mx.array] = []
            all_adv: list[float] = []
            sft_seqs: list[list[int]] = []
            sft_z_list: list[mx.array] = []
            batch_rewards: list[float] = []

            for ci in chosen_idx:
                item = pool[int(ci)]
                z_vec = item["z"]
                sft_seqs.append(item["tokens"])
                sft_z_list.append(z_vec)
                z_rep = mx.repeat(z_vec[None, :], group_size, axis=0)
                seqs = decoder.decode_batch_masked(z_rep, np_, temperature=0.7)
                res = oracle.eval_tokens_batch(
                    [{"num_params": np_, "tokens": s, "cases": item["cases"]} for s in seqs]
                )
                rewards = np.array(
                    [
                        float(r["execute_rate"])
                        + (0.5 if float(r["execute_rate"]) >= 1.0 else 0.0)
                        - 0.005 * len(s)
                        for r, s in zip(res, seqs)
                    ],
                    dtype=np.float32,
                )
                batch_rewards.extend(rewards.tolist())
                std = float(np.std(rewards))
                if std < 1e-4:
                    continue
                adv = (rewards - float(np.mean(rewards))) / (std + 1e-6)
                for s, a in zip(seqs, adv.tolist()):
                    all_seqs.append(s)
                    all_z.append(z_vec)
                    all_adv.append(float(np.clip(a, -3.0, 3.0)))

            if not all_seqs:
                continue

            z_arr = mx.stack(all_z, axis=0)
            np_arr = mx.full((len(all_seqs),), np_, dtype=mx.int32)
            inp, tgt, vmask, gmask = _build_rollout_tensors(all_seqs, np_)
            adv_arr = mx.array(np.asarray(all_adv, dtype=np.float32))
            old_lp = mx.stop_gradient(
                _compute_masked_token_logprobs(decoder, z_arr, np_arr, inp, tgt, vmask, gmask)
            )
            ref_lp = mx.stop_gradient(
                _compute_masked_token_logprobs(ref_decoder, z_arr, np_arr, inp, tgt, vmask, gmask)
            )
            mx.eval(old_lp, ref_lp)

            sft_z = mx.stack(sft_z_list, axis=0)
            sft_np = mx.full((len(sft_seqs),), np_, dtype=mx.int32)
            sft_inp, sft_tgt, sft_vmask, sft_gmask = _build_rollout_tensors(sft_seqs, np_)

            (loss_val, (_pl, kl_val)), grads = rl_vg(
                decoder,
                z_arr,
                np_arr,
                inp,
                tgt,
                vmask,
                gmask,
                old_lp,
                ref_lp,
                adv_arr,
                sft_z,
                sft_np,
                sft_inp,
                sft_tgt,
                sft_vmask,
                sft_gmask,
            )
            grads = _clip_grad_norm(grads, 0.5)
            rl_opt.update(decoder, grads)
            mx.eval(decoder.parameters(), rl_opt.state, loss_val, kl_val)
            rl_updates += 1

            if (step + 1) % 30 == 0 or step == 0:
                mr = round(float(np.mean(batch_rewards)), 4)
                lv = round(float(loss_val.item()), 4)
                kv = round(float(kl_val.item()), 4)
                rl_history.append(
                    {"step": float(step + 1), "mean_reward": mr, "loss": lv, "kl": kv}
                )
                print(
                    f"  RLVR step {step + 1:3d}/{rl_steps}: reward={mr:.4f} loss={lv:.4f} kl={kv:.4f}"
                )

        rl_secs = round(time.perf_counter() - t_rl0, 2)
        post_cval = evaluate_rows(
            decoder, encoder, corpus_val, probes, oracle, max_rows=500, smc_k=8
        )
        post_dsval = evaluate_rows(decoder, encoder, ds_val, probes, oracle, max_rows=500, smc_k=8)
        post_dstest = evaluate_rows(
            decoder, encoder, ds_test, probes, oracle, max_rows=500, smc_k=8
        )
        post_vb1 = evaluate_vectorbench_v1(root, decoder, encoder, oracle, smc_k=8)

        pre_combined = pre_cval["greedy_exact"] + pre_dsval["greedy_exact"]
        post_combined = post_cval["greedy_exact"] + post_dsval["greedy_exact"]
        promoted = post_combined >= pre_combined
        if promoted:
            save_decoder_safetensors(decoder, str(dec_v2_path))
            final_cval = post_cval
            final_dstest = post_dstest
            final_vb1 = post_vb1
            final_decoder = decoder
        else:
            final_cval = pre_cval
            final_dstest = pre_dstest
            final_vb1 = pre_vb1
            final_decoder = ref_decoder

        v1_dec = load_decoder_safetensors(str(models_dir / "decoder_v1.safetensors"))
        v1_enc = load_encoder_safetensors(str(models_dir / "spec_encoder_v1.safetensors"))
        assert isinstance(v1_enc, SpecEncoderV2)
        v1_cval = evaluate_rows(v1_dec, v1_enc, corpus_val, probes, oracle, max_rows=500, smc_k=8)
        v1_dstest = evaluate_rows(v1_dec, v1_enc, ds_test, probes, oracle, max_rows=500, smc_k=8)
        v1_vb1 = evaluate_vectorbench_v1(root, v1_dec, v1_enc, oracle, smc_k=8)

    parity = check_rust_parity(root, dec_v2_path, enc_v2_path, final_decoder, encoder)
    report = {
        "schema_version": 1,
        "dataset": ds_stats,
        "architecture": {
            "encoder": "SpecEncoderV2",
            "decoder": "LatentProgramTransformer",
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 4,
            "d_ff": 256,
            "decoder_bytes": dec_v2_path.stat().st_size,
            "encoder_bytes": enc_v2_path.stat().st_size,
        },
        "stage1_curriculum_sft": {
            "total_steps": total_sft_steps,
            "batch_size": batch_size,
            "elapsed_secs": sft_secs,
            "history": sft_history,
        },
        "stage2_ppo_grpo_rlvr": {
            "steps": rl_steps,
            "updates_applied": rl_updates,
            "elapsed_secs": rl_secs,
            "promoted_over_sft": promoted,
            "pre_val": {"corpus_val": pre_cval, "ds_val": pre_dsval},
            "post_val": {"corpus_val": post_cval, "ds_val": post_dsval},
            "history": rl_history,
        },
        "eval_comparison": {
            "v1_corpus_val": v1_cval,
            "v2_corpus_val": final_cval,
            "v1_dataset_v2_test": v1_dstest,
            "v2_dataset_v2_test": final_dstest,
            "v1_vectorbench_v1": {k: v for k, v in v1_vb1.items() if k != "per_task"},
            "v2_vectorbench_v1": final_vb1,
        },
        "rust_parity": parity,
    }
    out_path = root / "benchmarks" / "results" / "decoder_v2_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", out_path)
    print(json.dumps(report["eval_comparison"], indent=2))


if __name__ == "__main__":
    main()
