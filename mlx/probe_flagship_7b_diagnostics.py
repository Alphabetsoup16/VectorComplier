#!/usr/bin/env python3
"""Track 2: Fast Diagnostic Probe (`H_14` vs `H_22` vs `H_28` vs Fused + Raw `105` vs Macro-IR `120` + `AlgoBench_v1` Autopsy).

Runs in ~3 minutes on Apple Silicon to answer with hard data before launching `v12`:
  1. Single-pass 7B prefill extraction latency for `H_14`, `H_22`, and `H_28`.
  2. Held-out teacher-forced NLL & token accuracy across 5 fast probe decoders (`d=256, L=4`):
     - `H_14` raw `105`
     - `H_14` Macro-IR `120`
     - `H_22` Macro-IR `120`
     - `H_28` Macro-IR `120`
     - `fused 0.5*(H_14 + H_28)` Macro-IR `120`
  3. Detailed failure-mode autopsy of promoted `7B v10` (`models-v8.0.0`) across all 160 `AlgoBench_v1` tasks.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from algo_corpus_gen import build_algorithmic_and_long_corpus  # noqa: E402
from eval_typed_v1 import _scalar_matches  # noqa: E402
from macro_ir_codec import compress_to_macro_tokens  # noqa: E402
from train_contextual_adapter import Qwen25CoderExtractor  # noqa: E402
from train_direct_decoder import DirectLatentWasmDecoderMLX, _pack_decoder_batch  # noqa: E402
from train_direct_v3_and_in_llm_feedback import build_v6_direct_dataset  # noqa: E402
from train_latent_channel import _DualEvalClient  # noqa: E402
from train_typed_v2 import (  # noqa: E402
    CAT_TO_SIG,
    TYPED_NAME_TO_ID,
    TYPED_VOCAB_SIZE,
    TYPED_VOCAB_SIZE_V5,
)
from vc_mlx import parallel_eval_tasks, write_clean_json  # noqa: E402

DEFAULT_7B_DIR = Path("/tmp/vc-cache/qwen25-coder-7b")
DEFAULT_CORPUS_DIR = Path("/tmp/vc-cache/typed_corpus_v5")
DEFAULT_OUT = ROOT / "benchmarks" / "results" / "flagship_7b_diagnostic_probe_v12.json"
CACHE_MODELS_DIR = Path.home() / ".cache" / "vectorcompiler" / "models"
MAX_ENC_LEN = 64
MAX_SEQ_LEN = 128


def _extract_layers(
    ext: Qwen25CoderExtractor,
    prompts: list[str],
    *,
    batch_size: int = 16,
    max_seq_len: int = MAX_ENC_LEN,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Extract normalized `H_14`, `H_22`, `H_28` sequences and measure per-depth median ms."""

    def _run_to_layer(tok_ids: mx.array, mask_4d: mx.array, stop_at: int) -> mx.array:
        h = ext._embed_rows(tok_ids)
        for li in range(stop_at):
            lp = f"model.layers.{li}"
            hn = mx.fast.rms_norm(h, ext.weights[f"{lp}.input_layernorm.weight"], ext.rms_eps)
            q = mx.unflatten(
                ext._qlinear(hn, f"{lp}.self_attn.q_proj", with_bias=True),
                -1,
                (ext.n_heads, ext.head_dim),
            ).transpose(0, 2, 1, 3)
            k = mx.unflatten(
                ext._qlinear(hn, f"{lp}.self_attn.k_proj", with_bias=True),
                -1,
                (ext.n_kv_heads, ext.head_dim),
            ).transpose(0, 2, 1, 3)
            v = mx.unflatten(
                ext._qlinear(hn, f"{lp}.self_attn.v_proj", with_bias=True),
                -1,
                (ext.n_kv_heads, ext.head_dim),
            ).transpose(0, 2, 1, 3)
            q = ext.rope(q)
            k = ext.rope(k)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=ext.scale, mask=mask_4d)
            att = mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)
            h = h + ext._qlinear(att, f"{lp}.self_attn.o_proj", with_bias=False)
            mn = mx.fast.rms_norm(
                h, ext.weights[f"{lp}.post_attention_layernorm.weight"], ext.rms_eps
            )
            gate = nn.silu(ext._qlinear(mn, f"{lp}.mlp.gate_proj", with_bias=False))
            up = ext._qlinear(mn, f"{lp}.mlp.up_proj", with_bias=False)
            h = h + ext._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)
        return h

    def _run_all_three(tok_ids: mx.array, mask_4d: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        h = ext._embed_rows(tok_ids)
        h14: mx.array | None = None
        h22: mx.array | None = None
        for li in range(ext.n_layers):
            lp = f"model.layers.{li}"
            hn = mx.fast.rms_norm(h, ext.weights[f"{lp}.input_layernorm.weight"], ext.rms_eps)
            q = mx.unflatten(
                ext._qlinear(hn, f"{lp}.self_attn.q_proj", with_bias=True),
                -1,
                (ext.n_heads, ext.head_dim),
            ).transpose(0, 2, 1, 3)
            k = mx.unflatten(
                ext._qlinear(hn, f"{lp}.self_attn.k_proj", with_bias=True),
                -1,
                (ext.n_kv_heads, ext.head_dim),
            ).transpose(0, 2, 1, 3)
            v = mx.unflatten(
                ext._qlinear(hn, f"{lp}.self_attn.v_proj", with_bias=True),
                -1,
                (ext.n_kv_heads, ext.head_dim),
            ).transpose(0, 2, 1, 3)
            q = ext.rope(q)
            k = ext.rope(k)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=ext.scale, mask=mask_4d)
            att = mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)
            h = h + ext._qlinear(att, f"{lp}.self_attn.o_proj", with_bias=False)
            mn = mx.fast.rms_norm(
                h, ext.weights[f"{lp}.post_attention_layernorm.weight"], ext.rms_eps
            )
            gate = nn.silu(ext._qlinear(mn, f"{lp}.mlp.gate_proj", with_bias=False))
            up = ext._qlinear(mn, f"{lp}.mlp.up_proj", with_bias=False)
            h = h + ext._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)
            if li == 13:
                h14 = h
            elif li == 21:
                h22 = h
        assert h14 is not None and h22 is not None
        h28 = mx.fast.rms_norm(h, ext.weights["model.norm.weight"], ext.rms_eps)
        return h14, h22, h28

    # Benchmark single-prompt prefill latency at T=24 across layer depths.
    sample_ids = mx.array(
        [ext.tok.encode("Compute the sum of two signed 32-bit integers a and b.")[-24:]],
        dtype=mx.int32,
    )
    ts = int(sample_ids.shape[1])
    ar = np.arange(ts, dtype=np.int32)
    cmask = mx.array(
        np.where(ar[None, :] <= ar[:, None], 0.0, -60000.0).astype(np.float16)[None, None, :, :]
    )
    latencies: dict[str, float] = {}
    for depth in (14, 22, ext.n_layers):
        fn = mx.compile(lambda ti, m, _d=depth: _run_to_layer(ti, m, _d), shapeless=True)
        for _ in range(3):
            out = fn(sample_ids, cmask)
            mx.eval(out)
        times_ms: list[float] = []
        for _ in range(15):
            t0 = time.perf_counter()
            out = fn(sample_ids, cmask)
            mx.eval(out)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        latencies[f"layer_{depth}_median_ms"] = round(float(np.median(times_ms)), 2)

    all_fn = mx.compile(_run_all_three)
    h14_map: dict[str, np.ndarray] = {}
    h22_map: dict[str, np.ndarray] = {}
    h28_map: dict[str, np.ndarray] = {}
    pad_id = ext.tok.pad_id

    for s in range(0, len(prompts), batch_size):
        sub = prompts[s : s + batch_size]
        enc_ids = [ext.tok.encode(p)[-max_seq_len:] or [pad_id] for p in sub]
        max_t = max_seq_len
        b_arr = np.full((len(sub), max_t), pad_id, dtype=np.int32)
        valid_k = np.zeros((len(sub), max_t), dtype=bool)
        for i, ids in enumerate(enc_ids):
            b_arr[i, : len(ids)] = ids
            valid_k[i, : len(ids)] = True
        ar_b = np.arange(max_t, dtype=np.int32)
        allow = (ar_b[None, :] <= ar_b[:, None])[None, :, :] & valid_k[:, None, :]
        mask_4d = mx.array(np.where(allow[:, None, :, :], 0.0, -60000.0).astype(np.float16))
        h14_b, h22_b, h28_b = all_fn(mx.array(b_arr, dtype=mx.int32), mask_4d)
        mx.eval(h14_b, h22_b, h28_b)
        n14 = np.asarray(h14_b.astype(mx.float16))
        n22 = np.asarray(h22_b.astype(mx.float16))
        n28 = np.asarray(h28_b.astype(mx.float16))
        for i, p in enumerate(sub):
            ln = len(enc_ids[i])
            h14_map[p] = n14[i, :ln].copy()
            h22_map[p] = n22[i, :ln].copy()
            h28_map[p] = n28[i, :ln].copy()

    return h14_map, h22_map, h28_map, latencies


def _row_to_macro(row: dict[str, Any]) -> dict[str, Any]:
    tok_names = list(row.get("tok_names") or [])
    if not tok_names:
        return dict(row)
    ptypes = list(row.get("param_types") or ["i32"])
    locs = list(row["locals"]) if "locals" in row and row["locals"] is not None else None
    has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
    mac = compress_to_macro_tokens(tok_names, param_types=ptypes, locs=locs, has_memory=has_mem)
    out = dict(row)
    out["tok_names"] = mac
    out["ids"] = [TYPED_NAME_TO_ID[t] for t in mac]
    return out


def _eval_tf_metrics(
    dec: DirectLatentWasmDecoderMLX,
    rows: list[dict[str, Any]],
    seq_map: dict[str, np.ndarray],
) -> dict[str, Any]:
    tot_nll = 0.0
    tot_hits = 0
    tot_tok = 0
    fam_hits: dict[str, int] = collections.defaultdict(int)
    fam_tot: dict[str, int] = collections.defaultdict(int)
    for s in range(0, len(rows), 32):
        sub = rows[s : s + 32]
        h_pad, kv_mask, sigs, inp, tgt, tmask = _pack_decoder_batch(
            sub, seq_map, MAX_ENC_LEN, MAX_SEQ_LEN
        )
        logits, _ = dec(h_pad, kv_mask, sigs, inp, training=False)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lp, tgt[:, :, None], axis=-1).squeeze(-1)
        preds = mx.argmax(logits, axis=-1)
        mx.eval(nll, preds)
        nll_np = np.asarray(nll, dtype=np.float32)
        pred_np = np.asarray(preds, dtype=np.int32)
        tgt_np = np.asarray(tgt, dtype=np.int32)
        tm_np = np.asarray(tmask, dtype=np.float32)
        for i, r in enumerate(sub):
            valid = tm_np[i] > 0.5
            n_v = int(np.sum(valid))
            h_v = int(np.sum((pred_np[i] == tgt_np[i]) & valid))
            tot_nll += float(np.sum(nll_np[i][valid]))
            tot_hits += h_v
            tot_tok += n_v
            fam = str(r.get("family", r.get("category", "other")))
            fam_hits[fam] += h_v
            fam_tot[fam] += n_v
    return {
        "nll": round(tot_nll / max(tot_tok, 1), 4),
        "token_acc": round(tot_hits / max(tot_tok, 1), 4),
        "tokens": tot_tok,
        "by_family": {f: round(fam_hits[f] / max(fam_tot[f], 1), 4) for f in sorted(fam_tot)},
    }


def _train_probe(
    tag: str,
    train_rows: list[dict[str, Any]],
    plb_rows: list[dict[str, Any]],
    algo_rows: list[dict[str, Any]],
    seq_map: dict[str, np.ndarray],
    vocab_size: int,
    *,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1.2e-3,
    seed: int = 12001,
) -> dict[str, Any]:
    mx.random.seed(seed)
    rng = random.Random(seed)
    dec = DirectLatentWasmDecoderMLX(
        d_in=3584,
        d_model=256,
        n_layers=4,
        n_heads=4,
        d_ff=768,
        vocab_size=vocab_size,
        max_seq_len=MAX_SEQ_LEN,
        max_enc_len=MAX_ENC_LEN,
        dropout=0.05,
    )
    mx.eval(dec.parameters())
    total_steps = max(1, (len(train_rows) // batch_size) * epochs)
    sched = optim.cosine_decay(lr, total_steps, end=lr * 0.05)
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)

    def loss_fn(
        m: Any, h: mx.array, km: mx.array, sig: mx.array, inp: mx.array, tgt: mx.array, tm: mx.array
    ) -> mx.array:
        logits, sig_l = m(h, km, sig, inp, training=True)
        ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
        tok_l = mx.sum(ce * tm) / mx.maximum(mx.sum(tm), 1.0)
        return tok_l + 0.15 * nn.losses.cross_entropy(sig_l, sig, reduction="mean")

    vg = nn.value_and_grad(dec, loss_fn)
    state = [dec.state, opt.state]

    def step_fn(
        h: mx.array, km: mx.array, sig: mx.array, inp: mx.array, tgt: mx.array, tm: mx.array
    ) -> mx.array:
        loss, grads = vg(dec, h, km, sig, inp, tgt, tm)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        opt.update(dec, grads)
        return loss

    t0 = time.perf_counter()
    for _ep in range(epochs):
        shuf = list(train_rows)
        rng.shuffle(shuf)
        prev: mx.array | None = None
        for s in range(0, len(shuf) - batch_size + 1, batch_size):
            h, km, sig, inp, tgt, tm = _pack_decoder_batch(
                shuf[s : s + batch_size], seq_map, MAX_ENC_LEN, MAX_SEQ_LEN
            )
            if prev is not None:
                _ = prev.item()
            loss = step_fn(h, km, sig, inp, tgt, tm)
            mx.async_eval(state, loss)
            prev = loss
        if prev is not None:
            _ = prev.item()

    plb_m = _eval_tf_metrics(dec, plb_rows, seq_map)
    algo_m = _eval_tf_metrics(dec, algo_rows, seq_map)
    sec = round(time.perf_counter() - t0, 2)
    print(
        f"  [probe {tag:18s}] vocab={vocab_size} | PLB acc={plb_m['token_acc']:.4f} nll={plb_m['nll']:.3f} "
        f"| Algo acc={algo_m['token_acc']:.4f} nll={algo_m['nll']:.3f} ({sec:.1f}s)"
    )
    return {"tag": tag, "vocab_size": vocab_size, "plb": plb_m, "algo": algo_m, "seconds": sec}


def _classify_failure(pred_toks: list[str], ref_toks: list[str]) -> str:
    if pred_toks == ref_toks:
        return "exact_ast_match"
    is_const = lambda t: t.startswith(("i32_const_", "i64_const_", "f32_const_"))  # noqa: E731
    if len(pred_toks) == len(ref_toks) and all(
        (p == r) or (is_const(p) and is_const(r)) for p, r in zip(pred_toks, ref_toks, strict=True)
    ):
        return "constant_only_mismatch"
    if abs(len(pred_toks) - len(ref_toks)) > 8 or pred_toks.count("loop_void") != ref_toks.count(
        "loop_void"
    ):
        return "loop_idiom_or_len_mismatch"
    if any(t.startswith(("call_local_", "call_import_")) for t in ref_toks) and not any(
        t.startswith(("call_local_", "call_import_")) for t in pred_toks
    ):
        return "missing_helper_or_import_call"
    return "op_or_logic_mismatch"


def _autopsy_v10_algobench(
    binary: Path,
    dec_path: Path,
    h14_map: dict[str, np.ndarray],
    algo_tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run promoted `7B v10` (`models-v8.0.0`) on all 160 `AlgoBench_v1` tasks and bucket errors."""

    def _run_one(dc: _DualEvalClient, _idx: int, t: dict[str, Any]) -> dict[str, Any]:
        h_f16 = h14_map[str(t["prompt"])][-MAX_ENC_LEN:]
        res = (
            dc._latent.synth(
                h_f16,
                dtype="f16",
                adapter_weights=str(dec_path),
                param_types=list(t["param_types"]),
                result_type=str(t["result_type"]),
                locals=list(t.get("locals") or []) or None,
                helpers=list(t.get("helpers") or []) or None,
                imports=list(t.get("imports") or []) or None,
                memory_pages=t.get("memory_pages"),
                effort="fast",
            ).get("result")
            or {}
        )
        mod = res.get("module")
        tok_ids = res.get("tokens") or []
        from train_typed_v2 import TYPED_VOCAB_NAMES

        pred_names = [
            TYPED_VOCAB_NAMES[int(x)] for x in tok_ids if 0 <= int(x) < len(TYPED_VOCAB_NAMES)
        ]
        ref_names = list(t.get("ref_tokens") or [])

        passed = False
        if isinstance(mod, dict):
            cases = list(t.get("hidden_cases") or [])
            has_imp = bool(t.get("imports"))
            ok_all = True
            for c in cases:
                exp_mem = c.get("expect_memory_hex")
                kw: dict[str, Any] = {
                    "ir": mod,
                    "typed_args": c["args"],
                    "memory_hex": c.get("memory_hex"),
                    "fuel": 500_000,
                }
                if has_imp:
                    kw["link_builtin"] = True
                if exp_mem is not None:
                    kw["expect_memory_hex"] = exp_mem
                    kw["read_memory_len"] = max(8, len(str(exp_mem)) // 2)
                try:
                    r = dc._mcp.run(**kw)
                except Exception:
                    ok_all = False
                    break
                got = r.get("result_scalar")
                if not (
                    r.get("ok") and isinstance(got, dict) and _scalar_matches(got, c["expect"])
                ):
                    ok_all = False
                    break
                if exp_mem is not None and not r.get("matched_expect", False):
                    ok_all = False
                    break
            passed = ok_all

        bucket = "exact_pass" if passed else _classify_failure(pred_names, ref_names)
        return {
            "family": str(t["family"]),
            "bucket": bucket,
            "pred_len": len(pred_names),
            "ref_len": len(ref_names),
        }

    recs = parallel_eval_tasks(
        algo_tasks, _run_one, client_factory=lambda: _DualEvalClient(binary), max_workers=6
    )
    overall = collections.Counter(r["bucket"] for r in recs)
    by_fam: dict[str, dict[str, int]] = {}
    for r in recs:
        fam = r["family"]
        by_fam.setdefault(fam, collections.Counter())[r["bucket"]] += 1
    return {
        "overall_buckets": dict(overall),
        "by_family": {f: dict(c) for f, c in sorted(by_fam.items())},
        "mean_pred_len": round(float(np.mean([r["pred_len"] for r in recs])), 2),
        "mean_ref_len": round(float(np.mean([r["ref_len"] for r in recs])), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2 diagnostic probe for 7B v12")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_7B_DIR)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--train-size", type=int, default=1600)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    t0 = time.perf_counter()
    ds = build_v6_direct_dataset(args.binary, args.corpus_dir)
    plb_suite = ds["plb_suite"]
    algo_suite = json.loads((ROOT / "benchmarks" / "algo_bench_v1" / "suite.json").read_text())
    algo_tasks = list(algo_suite["tasks"])

    forb_p = {str(t["prompt"]).strip().lower() for t in algo_tasks} | {
        str(t["prompt"]).strip().lower() for t in plb_suite["zero_shot_tasks"]
    }
    forb_t = {tuple(t.get("ref_tokens") or []) for t in algo_tasks}
    algo_gen = build_algorithmic_and_long_corpus(args.binary, forb_p, forb_t)

    rng = random.Random(12000)
    train_raw: list[dict[str, Any]] = []
    # Stratified sample across built-in corpus + comp + algorithmic generator
    pools = [
        ([r for lst in algo_gen.values() for r in lst], args.train_size // 2),
        ([r for lst in ds["train_comp"].values() for r in lst], args.train_size // 4),
        ([r for lst in ds["train_corpus"].values() for r in lst], args.train_size // 4),
    ]
    for pool, take in pools:
        if not pool:
            continue
        items = list(pool)
        rng.shuffle(items)
        train_raw.extend(items[:take])
    # Filter to rows with tok_names and <= MAX_SEQ_LEN
    train_raw = [r for r in train_raw if r.get("tok_names") and len(r["tok_names"]) <= MAX_SEQ_LEN]
    train_raw = [
        r
        for r in train_raw
        if all(
            t in TYPED_NAME_TO_ID and TYPED_NAME_TO_ID[t] < TYPED_VOCAB_SIZE_V5
            for t in r["tok_names"]
        )
    ]
    train_macro = [_row_to_macro(r) for r in train_raw]

    plb_raw_rows: list[dict[str, Any]] = []
    for t in plb_suite["zero_shot_tasks"]:
        toks = list(t.get("tok_names") or t.get("ref_tokens") or [])
        if not toks or not all(
            x in TYPED_NAME_TO_ID and TYPED_NAME_TO_ID[x] < TYPED_VOCAB_SIZE_V5 for x in toks
        ):
            continue
        cat = str(t.get("category", "i32_core"))
        plb_raw_rows.append(
            {
                "prompt": str(t["prompt"]),
                "category": cat,
                "family": cat,
                "sig_id": int(t.get("sig_id", CAT_TO_SIG.get(cat, 0))),
                "param_types": list(t.get("param_types") or ["i32"]),
                "locals": list(t.get("locals") or []),
                "has_memory": bool(t.get("memory_pages") is not None),
                "tok_names": toks,
                "ids": [TYPED_NAME_TO_ID[x] for x in toks],
            }
        )
    plb_macro_rows = [_row_to_macro(r) for r in plb_raw_rows]

    algo_raw_rows: list[dict[str, Any]] = []
    for t in algo_tasks:
        toks = list(t["ref_tokens"])
        cat = str(t.get("category", "i32_core"))
        algo_raw_rows.append(
            {
                "prompt": str(t["prompt"]),
                "category": cat,
                "family": str(t["family"]),
                "sig_id": int(t.get("sig_id", CAT_TO_SIG.get(cat, 0))),
                "param_types": list(t["param_types"]),
                "locals": list(t.get("locals") or []),
                "has_memory": bool(t.get("memory_pages") is not None),
                "tok_names": toks,
                "ids": [TYPED_NAME_TO_ID[x] for x in toks],
            }
        )
    algo_macro_rows = [_row_to_macro(r) for r in algo_raw_rows]

    all_prompts = sorted(
        {str(r["prompt"]) for r in train_raw}
        | {str(r["prompt"]) for r in plb_raw_rows}
        | {str(r["prompt"]) for r in algo_raw_rows}
    )
    print(
        f"Probe dataset: train={len(train_raw)}, plb_eval={len(plb_raw_rows)}, algo_eval={len(algo_raw_rows)}, unique_prompts={len(all_prompts)}"
    )
    print("Extracting H_14, H_22, H_28 with full 7B...")
    ext = Qwen25CoderExtractor(args.model_dir, max_layer=None)
    h14_map, h22_map, h28_map, latencies = _extract_layers(ext, all_prompts)
    del ext
    gc.collect()
    mx.clear_cache()
    print("Prefill latencies (T=24):", latencies)

    fused_map = {
        p: (0.5 * (h14_map[p].astype(np.float32) + h28_map[p].astype(np.float32))).astype(
            np.float16
        )
        for p in all_prompts
    }

    probes = [
        _train_probe(
            "H14_raw105",
            train_raw,
            plb_raw_rows,
            algo_raw_rows,
            h14_map,
            TYPED_VOCAB_SIZE_V5,
            epochs=args.epochs,
        ),
        _train_probe(
            "H14_macro120",
            train_macro,
            plb_macro_rows,
            algo_macro_rows,
            h14_map,
            TYPED_VOCAB_SIZE,
            epochs=args.epochs,
        ),
        _train_probe(
            "H22_macro120",
            train_macro,
            plb_macro_rows,
            algo_macro_rows,
            h22_map,
            TYPED_VOCAB_SIZE,
            epochs=args.epochs,
        ),
        _train_probe(
            "H28_macro120",
            train_macro,
            plb_macro_rows,
            algo_macro_rows,
            h28_map,
            TYPED_VOCAB_SIZE,
            epochs=args.epochs,
        ),
        _train_probe(
            "Fused14_28_mac120",
            train_macro,
            plb_macro_rows,
            algo_macro_rows,
            fused_map,
            TYPED_VOCAB_SIZE,
            epochs=args.epochs,
        ),
    ]

    v10_dec = CACHE_MODELS_DIR / "direct_latent_decoder_7b_v1.safetensors"
    autopsy: dict[str, Any] = {}
    if v10_dec.is_file():
        print("\nRunning v10 (models-v8.0.0) failure autopsy on all 160 AlgoBench_v1 tasks...")
        autopsy = _autopsy_v10_algobench(args.binary, v10_dec, h14_map, algo_tasks)
        print("Autopsy overall:", autopsy["overall_buckets"])

    payload = {
        "schema_version": 1,
        "probe": "flagship_7b_diagnostic_probe_v12",
        "train_rows": len(train_raw),
        "epochs": args.epochs,
        "prefill_latencies_t24_ms": latencies,
        "mean_len_compression": {
            "train_raw_mean": round(float(np.mean([len(r["ids"]) for r in train_raw])), 2),
            "train_macro_mean": round(float(np.mean([len(r["ids"]) for r in train_macro])), 2),
            "algo_raw_mean": round(float(np.mean([len(r["ids"]) for r in algo_raw_rows])), 2),
            "algo_macro_mean": round(float(np.mean([len(r["ids"]) for r in algo_macro_rows])), 2),
        },
        "probes": probes,
        "v10_algobench_autopsy": autopsy,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    write_clean_json(args.out, payload)
    print(f"\nSaved diagnostic probe -> {args.out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
