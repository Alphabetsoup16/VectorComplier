#!/usr/bin/env python3
"""Flagship Qwen2.5-Coder-7B-Instruct-4bit Training & 5-Suite Evaluation Pipeline.

Trains the unified flagship 7B latent-execution stack (`d_in=3584`, `max_seq_len=128`,
`vocab_size=105`, layers `10..14`):
  1. Strict 5-suite leak-free corpus filtering against PLB, OrderSensitivity,
     SliceBench_v1, CompositionalBench_v1, and AlgoBench_v1, plus a 3-bucket stratified
     algorithmic/multi-loop corpus (`algo_corpus_gen.py`: bitwise, i64/f32, single loops,
     49..95-token nested/multi-phase loops, linear-memory array loops, compositional loops).
  2. Raw 7B Python text baseline (Turn-1 & Turn-2, n_public=4) on standalone AlgoBench_v1
     tasks and PromptLatentBench_v1 (or loaded via `--python-baseline-json`).
  3. Drop upper layers (`> 14`) and extract `(H_10, H_14)` once to packed `.safetensors`
     in `--cache-dir` (RAM-disciplined: H_14 resident in Stage 1, H_10 in Stage 2/3).
  4. Stage 1: DirectLatentWasmDecoderMLX(d_in=3584, max_seq_len=128, vocab_size=105) on H_14.
  5. Stage 2: Co-trained QwenMidLoraBlocks(layers 10..14) + warm-started Decoder; promote
     strict overall winner across all 5 suites.
  6. Stage 3: Frozen winning decoder + In-LLM Turn-2 LatentFeedbackProjectorMLX(d_out=3584)
     + Turn-2 QwenMidLoraBlocks evaluated on PLB (40) & AlgoBench_v1 (160).
  7. Emit 7B parity fixtures, promote winning checkpoints into `~/.cache/vectorcompiler/models/`,
     and write clean `benchmarks/results/flagship_7b_v8_results.json`.
"""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import random
import shutil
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
from model import _flatten_params  # noqa: E402
from train_contextual_adapter import Qwen25CoderExtractor  # noqa: E402
from train_direct_decoder import (  # noqa: E402
    DIRECT_MAX_ENC_LEN,
    DirectLatentWasmDecoderMLX,
    _emit_direct_parity_fixture,
    _eval_validation_teacher_forced,
    _load_direct_weights_cpu,
    _pack_decoder_batch,
    _save_direct_checkpoint,
)
from train_direct_v2_and_feedback import (  # noqa: E402
    _emit_feedback_parity_fixture,
    _eval_slice_and_comp_zero_shot,
    _save_feedback_proj_checkpoint,
)
from train_direct_v3_and_in_llm_feedback import build_v6_direct_dataset  # noqa: E402
from train_in_latent_feedback import (  # noqa: E402
    FEEDBACK_D_HID,
    FEEDBACK_NUM_TOKENS,
    LatentFeedbackProjectorMLX,
    _encode_obs_spec_batch,
    _eval_qwen_python_2turn,
    _fallback_zero_scalar,
    _forward_lora_injected_h12,
    _inject_h8_batch_vec,
    _load_cases_index,
    _pack_h10_injection_batch,
)
from train_latent_channel import (  # noqa: E402
    QwenMidLoraBlocks,
    _DualEvalClient,
    _eval_manifold_resampler_e2e,
    _save_lora_checkpoint,
    extract_mid_sequences,
)
from train_typed_v2 import (  # noqa: E402
    CATEGORIES,
    TYPED_BOS_ID,
    TYPED_VOCAB_SIZE,
    TypedSpecEncoder,
    TypedSpecEncoderCaftV2,
    encode_typed_pairs_v2_np,
)
from vc_mlx import (  # noqa: E402
    Z_DIM,
    load_packed_sequence_cache,
    parallel_eval_tasks,
    save_packed_sequence_cache,
    write_clean_json,
)
from vectorcompiler import ManifoldClient  # noqa: E402

FLAGSHIP_MODEL_NAME = "Qwen2.5-Coder-7B-Instruct-4bit"
DEFAULT_7B_DIR = Path("/tmp/vc-cache/qwen25-coder-7b")
DEFAULT_CORPUS_DIR = Path("/tmp/vc-cache/typed_corpus_v5")
DEFAULT_CACHE_DIR = Path("/tmp/vc-cache")
CACHE_MODELS_DIR = Path.home() / ".cache" / "vectorcompiler" / "models"

FLAGSHIP_D_IN = 3584
FLAGSHIP_LAYER_START = 10
FLAGSHIP_LAYER_END = 14
FLAGSHIP_MAX_SEQ_LEN = 128
FLAGSHIP_MAX_ENC_LEN = DIRECT_MAX_ENC_LEN  # 64
FLAGSHIP_VOCAB_SIZE = TYPED_VOCAB_SIZE  # 105
FLAGSHIP_DEFAULT_D_MODEL = 384
FLAGSHIP_DEFAULT_N_LAYERS = 8
FLAGSHIP_DEFAULT_N_HEADS = 6
FLAGSHIP_DEFAULT_D_FF = 1280


def _load_typed_spec_encoder(enc_path: Path) -> TypedSpecEncoder | TypedSpecEncoderCaftV2:
    enc_w = mx.load(str(enc_path))
    enc: TypedSpecEncoder | TypedSpecEncoderCaftV2 = (
        TypedSpecEncoderCaftV2() if "sub_fc.weight" in enc_w else TypedSpecEncoder()
    )
    enc.load_weights([(k, v.astype(mx.float32)) for k, v in enc_w.items()])
    mx.eval(enc.parameters())
    return enc


def _filter_rows_against_suites(
    rows: list[dict[str, Any]],
    forbidden_prompts: set[str],
    forbidden_tokens: set[tuple[str, ...]],
    forbidden_digests: set[str],
) -> tuple[list[dict[str, Any]], int]:
    kept: list[dict[str, Any]] = []
    dropped = 0
    for r in rows:
        pl = str(r.get("prompt", "")).strip().lower()
        tt = tuple(r.get("tok_names") or [])
        dg = str(r.get("digest", ""))
        if pl in forbidden_prompts or tt in forbidden_tokens or (dg and dg in forbidden_digests):
            dropped += 1
            continue
        if len(tt) > FLAGSHIP_MAX_SEQ_LEN or not tt:
            dropped += 1
            continue
        kept.append(r)
    return kept, dropped


def _check_algo_cases(
    client: ManifoldClient,
    mod: dict[str, Any],
    cases: list[dict[str, Any]],
) -> bool:
    has_imports = bool(mod.get("imports"))
    for hc in cases:
        exp_mem = hc.get("expect_memory_hex")
        run_kwargs: dict[str, Any] = {
            "ir": mod,
            "typed_args": hc["args"],
            "memory_hex": hc.get("memory_hex"),
            "fuel": 200_000,
        }
        if has_imports:
            run_kwargs["link_builtin"] = True
        if exp_mem is not None:
            run_kwargs["expect_memory_hex"] = exp_mem
            run_kwargs["read_memory_len"] = max(8, len(str(exp_mem)) // 2)
        try:
            res = client.run(**run_kwargs)
        except Exception:
            return False
        if not res.get("ok"):
            return False
        got = res.get("result_scalar")
        if not isinstance(got, dict) or not _scalar_matches(got, hc["expect"]):
            return False
        if exp_mem is not None and not res.get("matched_expect", False):
            return False
    return True


def _eval_algo_bench_zero_shot(
    binary: Path,
    decoder_path: Path,
    seq_map: dict[str, np.ndarray],
    algo_suite: dict[str, Any],
    *,
    lora: QwenMidLoraBlocks | None = None,
    extractor: Qwen25CoderExtractor | None = None,
    effort: str = "fast",
) -> dict[str, Any]:
    tasks = list(algo_suite["tasks"])
    eff_cache: dict[str, np.ndarray] = {}
    for t in tasks:
        p = str(t["prompt"])
        arr = seq_map[p][-FLAGSHIP_MAX_ENC_LEN:].astype(np.float32)
        if lora is not None and extractor is not None:
            out = lora(mx.array(arr[None, :, :], dtype=mx.float32), None, extractor)[0]
            mx.eval(out)
            arr = np.array(out.astype(mx.float32), copy=False)
        eff_cache[p] = arr.astype(np.float16)

    def _eval_one(
        dc: _DualEvalClient, _i: int, t: dict[str, Any]
    ) -> tuple[str, bool, bool, bool, float]:
        p = str(t["prompt"])
        t0 = time.perf_counter()
        try:
            res = dc._latent.synth(
                eff_cache[p],
                dtype="f16",
                adapter_weights=str(decoder_path),
                param_types=list(t["param_types"]),
                result_type=str(t["result_type"]),
                locals=list(t["locals"]) if t.get("locals") else None,
                helpers=list(t["helpers"]) if t.get("helpers") else None,
                imports=list(t["imports"]) if t.get("imports") else None,
                memory_pages=t.get("memory_pages"),
                effort=effort,
                budget_ms=2500,
            ).get("result")
        except Exception:
            res = {}
        ms = (time.perf_counter() - t0) * 1000.0
        mod = res.get("module") if isinstance(res, dict) else None
        valid = isinstance(mod, dict)
        solved = valid and _check_algo_cases(dc._mcp, mod, list(t["hidden_cases"]))
        return str(t["family"]), bool(t.get("long_gt_48")), valid, solved, ms

    out = parallel_eval_tasks(
        tasks, _eval_one, client_factory=lambda: _DualEvalClient(binary), max_workers=6
    )
    by_fam: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"total": 0, "valid": 0, "solved": 0}
    )
    long_tot = 0
    long_valid = 0
    long_solved = 0
    latencies: list[float] = []
    tot_valid = 0
    tot_solved = 0
    for fam, is_long, valid, solved, ms in out:
        by_fam[fam]["total"] += 1
        if valid:
            tot_valid += 1
            by_fam[fam]["valid"] += 1
        if solved:
            tot_solved += 1
            by_fam[fam]["solved"] += 1
        if is_long:
            long_tot += 1
            if valid:
                long_valid += 1
            if solved:
                long_solved += 1
        latencies.append(ms)

    return {
        "tasks": len(tasks),
        "valid": tot_valid,
        "valid_rate": round(tot_valid / max(len(tasks), 1), 4),
        "solved": tot_solved,
        "solve_rate": round(tot_solved / max(len(tasks), 1), 4),
        "long_gt_48": {
            "total": long_tot,
            "valid": long_valid,
            "solved": long_solved,
            "solve_rate": round(long_solved / max(long_tot, 1), 4),
        },
        "median_ms": round(float(np.median(latencies)) if latencies else 0.0, 2),
        "by_family": {k: dict(by_fam[k]) for k in sorted(by_fam)},
        "code_tokens_emitted": 0,
    }


def _eval_all_5_suites(
    binary: Path,
    decoder_path: Path,
    seq_map: dict[str, np.ndarray],
    *,
    lora: QwenMidLoraBlocks | None,
    extractor: Qwen25CoderExtractor | None,
    plb_suite: dict[str, Any],
    order_tasks: list[dict[str, Any]],
    slice_pairs: list[tuple[dict[str, Any], str]],
    comp_pairs: list[tuple[dict[str, Any], str]],
    algo_suite: dict[str, Any],
) -> dict[str, Any]:
    e2e = _eval_manifold_resampler_e2e(
        binary,
        decoder_path,
        seq_map,
        lora=lora,
        extractor=extractor,
        plb_suite=plb_suite,
        order_tasks=order_tasks,
    )
    if lora is not None and extractor is not None:
        eff_sc: dict[str, np.ndarray] = {}
        for _, p in slice_pairs + comp_pairs:
            arr = seq_map[p][-FLAGSHIP_MAX_ENC_LEN:].astype(np.float32)
            out = lora(mx.array(arr[None, :, :], dtype=mx.float32), None, extractor)[0]
            mx.eval(out)
            eff_sc[p] = np.array(out.astype(mx.float32), copy=False).astype(np.float16)
    else:
        eff_sc = seq_map

    sc_fast = _eval_slice_and_comp_zero_shot(
        binary, decoder_path, eff_sc, slice_pairs, comp_pairs, effort="fast"
    )
    sc_th = _eval_slice_and_comp_zero_shot(
        binary, decoder_path, eff_sc, slice_pairs, comp_pairs, effort="thorough"
    )
    algo_fast = _eval_algo_bench_zero_shot(
        binary, decoder_path, seq_map, algo_suite, lora=lora, extractor=extractor, effort="fast"
    )
    algo_th = _eval_algo_bench_zero_shot(
        binary, decoder_path, seq_map, algo_suite, lora=lora, extractor=extractor, effort="thorough"
    )
    return {
        "plb_and_order": e2e,
        "slice_comp_fast": sc_fast,
        "slice_comp_thorough": sc_th,
        "algo_fast": algo_fast,
        "algo_thorough": algo_th,
    }


def _mine_direct_turn1_rollouts_flagship(
    binary: Path,
    dec_path: Path,
    enc: Any,
    pool_rows: list[dict[str, Any]],
    cases_idx: dict[tuple[int, str], tuple[list[dict[str, Any]], list[str], int | None]],
    seq_map: dict[str, np.ndarray],
    *,
    max_rows: int = 2400,
) -> list[dict[str, Any]]:
    """Mine Turn-1 rollouts using inline verified `cases` (distilled) or `cases_idx`."""
    rng = random.Random(8050)
    eligible: list[tuple[dict[str, Any], list[dict[str, Any]], list[str], int | None]] = []
    for r in pool_rows:
        p = str(r.get("prompt", ""))
        if p not in seq_map:
            continue
        inline = r.get("cases")
        if isinstance(inline, list) and len(inline) >= 4:
            locs = list(r.get("locals") or [])
            mp = r.get("memory_pages")
            eligible.append((r, inline, locs, mp))
        else:
            entry = cases_idx.get((int(r["sig_id"]), str(r.get("digest", ""))))
            if entry is not None and len(entry[0]) >= 4:
                eligible.append((r, entry[0], entry[1], entry[2]))

    by_cat: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]], list[str], int | None]]] = (
        collections.defaultdict(list)
    )
    for item in eligible:
        by_cat[str(item[0].get("category", "i32_core"))].append(item)
    per_cat = max(1, max_rows // max(len(by_cat), 1))
    sampled: list[tuple[dict[str, Any], list[dict[str, Any]], list[str], int | None]] = []
    for lst in by_cat.values():
        k = min(per_cat, len(lst))
        sampled.extend(rng.sample(lst, k=k))
    rng.shuffle(sampled)

    def _mine_one(
        dc: _DualEvalClient,
        idx: int,
        item: tuple[dict[str, Any], list[dict[str, Any]], list[str], int | None],
    ) -> dict[str, Any] | None:
        row, cases, locs, mem_pages = item
        n_pub = 2 if (idx % 2 == 0) else 4
        pub_cases = cases[:n_pub]
        helpers = list(row["helpers"]) if row.get("helpers") else None
        imports = list(row["imports"]) if row.get("imports") else None
        valid, _mod, pass_rate, obs_f_s, obs_m_s = _evaluate_turn1_feedback_general(
            dc,
            h_f16=seq_map[str(row["prompt"])][-FLAGSHIP_MAX_ENC_LEN:],
            dec_path=dec_path,
            param_types=list(row["param_types"]),
            result_type=str(row["result_type"]),
            pub_cases=pub_cases,
            locs=locs or None,
            helpers=helpers,
            imports=imports,
            memory_pages=mem_pages,
            effort="fast",
        )
        return {
            "row": row,
            "pass_rate": float(pass_rate),
            "valid": bool(valid),
            "pair_f": obs_f_s,
            "pair_m": obs_m_s,
        }

    raw = parallel_eval_tasks(
        sampled, _mine_one, client_factory=lambda: _DualEvalClient(binary), max_workers=6
    )
    mined = [r for r in raw if r is not None]
    if not mined:
        return []
    pair_f = np.stack([m["pair_f"] for m in mined], axis=0)
    pair_m = np.stack([m["pair_m"] for m in mined], axis=0)
    sigs = np.asarray([int(m["row"]["sig_id"]) for m in mined], dtype=np.int32)
    z_obs, z_spec = _encode_obs_spec_batch(enc, pair_f, pair_m, sigs)
    for i, m in enumerate(mined):
        m["z_obs"] = z_obs[i]
        m["z_spec"] = z_spec[i]
    fails = [m for m in mined if m["pass_rate"] < 0.999]
    passes = [m for m in mined if m["pass_rate"] >= 0.999]
    keep = fails + passes[: max(250, len(fails) // 2)]
    print(
        f"Mined {len(mined)} flagship Turn-1 rollouts (failures={len(fails)}, pass_anchors={len(keep) - len(fails)})"
    )
    return keep


def _train_direct_stage_7b(
    *,
    tag: str,
    dec: Any,
    lora: QwenMidLoraBlocks | None,
    extractor: Qwen25CoderExtractor | None,
    train_corpus: dict[str, list[dict[str, Any]]],
    train_comp: dict[str, list[dict[str, Any]]],
    train_algo: dict[str, list[dict[str, Any]]],
    val_rows: list[dict[str, Any]],
    long_val_rows: list[dict[str, Any]],
    seq_map: dict[str, np.ndarray],
    epochs: int,
    n_per_cat: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    class _StageModel(nn.Module):
        def __init__(self, d: Any, l_blk: QwenMidLoraBlocks | None) -> None:
            super().__init__()
            self.dec = d
            if l_blk is not None:
                self.lora = l_blk

    stage_mod = _StageModel(dec, lora)
    mx.eval(stage_mod.parameters())

    steps_per_epoch = max(1, (n_per_cat * len(CATEGORIES)) // max(batch_size, 1))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, min(steps_per_epoch, total_steps // 10))
    lr_sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.05, lr, warmup_steps),
            optim.cosine_decay(lr, max(1, total_steps - warmup_steps), end=lr * 0.05),
        ],
        [warmup_steps],
    )
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01)
    rng = random.Random(seed)

    def loss_fn(
        m: _StageModel,
        h_seq: mx.array,
        kv_mask: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tmask: mx.array,
    ) -> mx.array:
        if hasattr(m, "lora") and extractor is not None:
            h_eff = m.lora(h_seq, kv_mask, extractor)
        else:
            h_eff = h_seq
        tok_logits, sig_logits = m.dec(h_eff, kv_mask, sigs, inp, training=True)
        log_probs = tok_logits - mx.logsumexp(tok_logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(log_probs, tgt[:, :, None], axis=-1).squeeze(-1)
        smooth = -mx.mean(log_probs, axis=-1)
        tok_ce = 0.98 * nll + 0.02 * smooth
        tok_loss = mx.sum(tok_ce * tmask) / mx.maximum(mx.sum(tmask), 1.0)
        sig_ce = nn.losses.cross_entropy(sig_logits, sigs, reduction="mean")
        return tok_loss + 0.25 * sig_ce

    loss_and_grad = nn.value_and_grad(stage_mod, loss_fn)
    state = [stage_mod.state, opt.state]

    def step_fn(
        h_seq: mx.array,
        kv_mask: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tmask: mx.array,
    ) -> mx.array:
        loss, grads = loss_and_grad(stage_mod, h_seq, kv_mask, sigs, inp, tgt, tmask)
        opt.update(stage_mod, grads)
        return loss

    compiled_step = mx.compile(step_fn, inputs=state, outputs=state)
    best_val_acc = -1.0
    best_dec_w = [(k, mx.array(v)) for k, v in _flatten_params(dec.parameters()).items()]
    best_lora_w = (
        [(k, mx.array(v)) for k, v in _flatten_params(lora.parameters()).items()]
        if lora is not None
        else None
    )
    t0 = time.perf_counter()

    enriched_algo = sum(len(v) for v in train_algo.values()) >= 1800
    eval_eps = {1, 4, 8, 12, 16, 20, 24, 28, epochs}
    for ep in range(1, epochs + 1):
        # Stratified 3-bucket sampling: 55% distilled+algo / 25% comp+slice / 20% base when enriched
        pool: list[dict[str, Any]] = []
        for c in CATEGORIES:
            corpus_c = train_corpus.get(c, [])
            comp_c = train_comp.get(c, [])
            algo_c = train_algo.get(c, [])
            if enriched_algo:
                n_algo = min(len(algo_c) * 4, round(n_per_cat * 0.42)) if algo_c else 0
                n_comp = min(len(comp_c) * 3, round(n_per_cat * 0.25)) if comp_c else 0
            else:
                n_algo = round(n_per_cat * 0.35) if algo_c else 0
                n_comp = min(len(comp_c), round(n_per_cat * 0.30)) if comp_c else 0
            n_corp = n_per_cat - n_algo - n_comp
            if n_corp > 0 and corpus_c:
                pool.extend(rng.choices(corpus_c, k=n_corp))
            if n_comp > 0:
                pool.extend(rng.choices(comp_c, k=n_comp))
            if n_algo > 0:
                pool.extend(rng.choices(algo_c, k=n_algo))
        rng.shuffle(pool)

        losses: list[float] = []
        prev_loss: mx.array | None = None
        for s in range(0, len(pool) - batch_size + 1, batch_size):
            batch = pool[s : s + batch_size]
            h_pad, kv_mask, sigs, inp, tgt, tmask = _pack_decoder_batch(
                batch, seq_map, dec.max_enc_len, dec.max_seq_len
            )
            long_w = mx.array(
                [
                    1.50 if len(r["ids"]) > 48 else (1.35 if len(r["ids"]) > 24 else 1.0)
                    for r in batch
                ],
                dtype=mx.float32,
            )[:, None]
            tmask = tmask * long_w
            if prev_loss is not None:
                losses.append(float(prev_loss.item()))
            loss = compiled_step(h_pad, kv_mask, sigs, inp, tgt, tmask)
            mx.async_eval(state, loss)
            prev_loss = loss
        if prev_loss is not None:
            losses.append(float(prev_loss.item()))

        if ep in eval_eps:
            vm = _eval_validation_teacher_forced(
                dec, val_rows, seq_map, lora=lora, extractor=extractor
            )
            l_str = ""
            if long_val_rows:
                lvm = _eval_validation_teacher_forced(
                    dec, long_val_rows, seq_map, lora=lora, extractor=extractor
                )
                l_str = f" val_long_tok={lvm['val_token_acc']:.4f}"
            print(
                f"  [{tag}] ep={ep:02d}/{epochs} loss={float(np.mean(losses)):.4f} "
                f"val_tok={vm['val_token_acc']:.4f}{l_str} val_sig={vm['val_sig_acc']:.4f} "
                f"({time.perf_counter() - t0:.1f}s)"
            )
            if vm["val_token_acc"] > best_val_acc:
                best_val_acc = vm["val_token_acc"]
                best_dec_w = [
                    (k, mx.array(v)) for k, v in _flatten_params(dec.parameters()).items()
                ]
                if lora is not None:
                    best_lora_w = [
                        (k, mx.array(v)) for k, v in _flatten_params(lora.parameters()).items()
                    ]
        if lora is not None:
            mx.clear_cache()

    dec.load_weights(best_dec_w)
    mx.eval(dec.parameters())
    if lora is not None and best_lora_w is not None:
        lora.load_weights(best_lora_w)
        mx.eval(lora.parameters())

    final_vm = _eval_validation_teacher_forced(
        dec, val_rows, seq_map, lora=lora, extractor=extractor
    )
    out_info: dict[str, Any] = {
        "val": final_vm,
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    if long_val_rows:
        out_info["long_val"] = _eval_validation_teacher_forced(
            dec, long_val_rows, seq_map, lora=lora, extractor=extractor
        )
    return out_info


def _train_in_llm_feedback_stage_7b(
    *,
    frozen_dec: Any,
    fb_proj: LatentFeedbackProjectorMLX,
    lora: QwenMidLoraBlocks,
    ext: Qwen25CoderExtractor,
    mined_rows: list[dict[str, Any]],
    h10_map: dict[str, np.ndarray],
    epochs: int = 12,
    batch_size: int = 24,
    lr: float = 3e-4,
) -> dict[str, Any]:
    """Train H_10 soft-token injector + L10..14 LoRA into FROZEN 128-token DirectLatentWasmDecoder."""
    max_seq = int(frozen_dec.max_seq_len)
    max_enc = int(frozen_dec.max_enc_len)
    step_bucket = 16 if max_seq > 64 else 8

    class _FeedbackBridgeModel(nn.Module):
        def __init__(self, f: LatentFeedbackProjectorMLX, l_blk: QwenMidLoraBlocks) -> None:
            super().__init__()
            self.fb = f
            self.lora = l_blk

    model = _FeedbackBridgeModel(fb_proj, lora)
    mx.eval(model.parameters())
    rng = random.Random(7030)

    steps_per_ep = max(1, len(mined_rows) // batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, steps_per_ep)
    sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.1, lr, warmup_steps),
            optim.cosine_decay(lr, max(1, total_steps - warmup_steps), end=lr * 0.05),
        ],
        [warmup_steps],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)

    def _masked_ce(logits: mx.array, tgt: mx.array, tmask: mx.array) -> mx.array:
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lp, tgt[:, :, None], axis=-1).squeeze(-1)
        smooth = -mx.mean(lp, axis=-1)
        ce = 0.98 * nll + 0.02 * smooth
        return mx.sum(ce * tmask) / mx.maximum(mx.sum(tmask), 1.0)

    def loss_fn(
        m: _FeedbackBridgeModel,
        h_pad: mx.array,
        kv_mask: mx.array,
        lengths: mx.array,
        z_obs: mx.array,
        z_spec: mx.array,
        pr: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tmask: mx.array,
    ) -> mx.array:
        soft = m.fb(z_obs, z_spec, pr)
        h_in = _inject_h8_batch_vec(h_pad, lengths, soft)
        h14_t2 = m.lora(h_in, kv_mask, ext)
        logits, sig_logits = frozen_dec(h14_t2, kv_mask, sigs, inp, training=True)
        return _masked_ce(logits, tgt, tmask) + 0.25 * nn.losses.cross_entropy(
            sig_logits, sigs, reduction="mean"
        )

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def step_fn(
        h_pad: mx.array,
        kv_mask: mx.array,
        lengths: mx.array,
        z_obs: mx.array,
        z_spec: mx.array,
        pr: mx.array,
        sigs: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tmask: mx.array,
    ) -> mx.array:
        loss, grads = vg(
            model,
            h_pad,
            kv_mask,
            lengths,
            z_obs,
            z_spec,
            pr,
            sigs,
            inp,
            tgt,
            tmask,
        )
        opt.update(model, grads)
        return loss

    compiled_step = mx.compile(step_fn, inputs=state, outputs=state)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        shuf = list(mined_rows)
        rng.shuffle(shuf)
        losses: list[float] = []
        prev_loss: mx.array | None = None
        for s in range(0, len(shuf) - batch_size + 1, batch_size):
            sub = shuf[s : s + batch_size]
            seqs = [h10_map[str(m["row"]["prompt"])][-max_enc:] for m in sub]
            h_pad, kv_mask, lengths = _pack_h10_injection_batch(
                seqs, max_enc_len=max_enc, num_soft=FEEDBACK_NUM_TOKENS
            )
            bsz = len(sub)
            rows = [m["row"] for m in sub]
            raw_len = max(min(len(r["ids"]), max_seq) for r in rows)
            seq_len = min(max_seq, ((raw_len + step_bucket - 1) // step_bucket) * step_bucket)
            sigs = np.asarray([int(r["sig_id"]) for r in rows], dtype=np.int32)
            inp = np.full((bsz, seq_len), TYPED_BOS_ID, dtype=np.int32)
            tgt = np.zeros((bsz, seq_len), dtype=np.int32)
            tmask = np.zeros((bsz, seq_len), dtype=np.float32)
            for i, r in enumerate(rows):
                ids = [int(t) for t in r["ids"][:seq_len]]
                ln = len(ids)
                tgt[i, :ln] = ids
                tmask[i, :ln] = 1.0
                if ln > 1:
                    inp[i, 1:ln] = ids[:-1]
            z_obs = mx.array(np.stack([m["z_obs"] for m in sub], axis=0), dtype=mx.float32)
            z_spec = mx.array(np.stack([m["z_spec"] for m in sub], axis=0), dtype=mx.float32)
            pr = mx.array([m["pass_rate"] for m in sub], dtype=mx.float32)
            if prev_loss is not None:
                losses.append(float(prev_loss.item()))
            loss = compiled_step(
                h_pad,
                kv_mask,
                lengths,
                z_obs,
                z_spec,
                pr,
                mx.array(sigs, dtype=mx.int32),
                mx.array(inp, dtype=mx.int32),
                mx.array(tgt, dtype=mx.int32),
                mx.array(tmask, dtype=mx.float32),
            )
            mx.async_eval(state, loss)
            prev_loss = loss
        if prev_loss is not None:
            losses.append(float(prev_loss.item()))

        if ep in (1, 4, 8, epochs):
            print(
                f"  [stage3_in_llm] ep={ep:02d}/{epochs} loss={float(np.mean(losses)):.4f} "
                f"({time.perf_counter() - t0:.1f}s)"
            )
        mx.clear_cache()

    return {"train_seconds": round(time.perf_counter() - t0, 2), "epochs": epochs}


def _score_candidate_cases_wasmtime(
    client: ManifoldClient,
    mod: dict[str, Any],
    cases: list[dict[str, Any]],
) -> tuple[int, int, bool]:
    """Execute up to 12 Rattle-style twin oracle cases in Wasmtime and return `(passed, total, any_ok)`."""
    eval_cases = cases[:12]
    total = len(eval_cases)
    if total == 0:
        return 0, 0, False
    has_imports = bool(mod.get("imports"))
    has_memory = any(
        c.get("memory_hex") is not None or c.get("expect_memory_hex") is not None
        for c in eval_cases
    )
    if not has_memory:
        try:
            res = client.run(
                ir=mod,
                cases=[{"typed_args": c["args"]} for c in eval_cases],
                fuel=200_000,
                link_builtin=has_imports,
            )
        except Exception:
            res = None
        if isinstance(res, dict) and isinstance(res.get("batch_results"), list):
            br = res["batch_results"]
            if len(br) == total:
                passed = 0
                for c, item in zip(eval_cases, br, strict=True):
                    got = item.get("result_scalar")
                    if isinstance(got, dict) and _scalar_matches(got, c["expect"]):
                        passed += 1
                return passed, total, True

    passed = 0
    any_ok = False
    for c in eval_cases:
        exp_mem = c.get("expect_memory_hex")
        run_kwargs: dict[str, Any] = {
            "ir": mod,
            "typed_args": c["args"],
            "memory_hex": c.get("memory_hex"),
            "fuel": 200_000,
        }
        if has_imports:
            run_kwargs["link_builtin"] = True
        if exp_mem is not None:
            run_kwargs["expect_memory_hex"] = exp_mem
            run_kwargs["read_memory_len"] = max(8, len(str(exp_mem)) // 2)
        try:
            res = client.run(**run_kwargs)
        except Exception:
            continue
        if not res.get("ok"):
            continue
        any_ok = True
        got = res.get("result_scalar")
        mem_ok = True if exp_mem is None else bool(res.get("matched_expect", False))
        if isinstance(got, dict) and _scalar_matches(got, c["expect"]) and mem_ok:
            passed += 1
    return passed, total, any_ok


def _normalize_rl_entry(
    row: dict[str, Any],
    cases_idx: dict[tuple[int, str], tuple[list[dict[str, Any]], list[str], int | None]],
) -> dict[str, Any] | None:
    """Resolve explicit execution spec + >=4 twin oracle cases for RL sampling."""
    inline = row.get("cases")
    if isinstance(inline, list) and len(inline) >= 4:
        cases = list(inline)
        locs = list(row.get("locals") or [])
        mp = row.get("memory_pages")
    else:
        entry = cases_idx.get((int(row["sig_id"]), str(row.get("digest", ""))))
        if entry is None or len(entry[0]) < 4:
            return None
        cases, locs, mp = list(entry[0]), list(entry[1]), entry[2]
    ptypes = list(row.get("param_types") or [str(a["type"]) for a in cases[0]["args"]])
    rtype = str(row.get("result_type") or cases[0]["expect"]["type"])
    helpers = list(row["helpers"]) if row.get("helpers") else None
    imports = list(row["imports"]) if row.get("imports") else None
    return {
        "row": row,
        "cases": cases,
        "param_types": ptypes,
        "result_type": rtype,
        "locals": locs,
        "memory_pages": mp,
        "helpers": helpers,
        "imports": imports,
    }


def _unpack_masks_u32(masks_u32: list[list[int]] | np.ndarray, vocab_size: int) -> np.ndarray:
    """Unpack per-step `[L, 4|5]` u32 bitmasks into `[L, vocab_size]` boolean array."""
    arr = np.asarray(masks_u32, dtype=np.uint32)
    if arr.ndim != 2 or arr.shape[1] not in (4, 5):
        raise ValueError(f"Expected masks_u32 shape (L, 4) or (L, 5), got {arr.shape}")
    cid = np.arange(vocab_size, dtype=np.uint32)
    word_idx = cid // 32
    bit_mask = np.uint32(1) << (cid % 32)
    return (arr[:, word_idx] & bit_mask[None, :]) != 0


def _stratified_cap_anchors(
    pools: list[tuple[dict[str, list[dict[str, Any]]], float]],
    max_rows: int,
    seed: int = 8099,
) -> None:
    """In-place stratified cap across training dicts so warm-start extraction stays compact."""
    if max_rows <= 0:
        return
    rng = random.Random(seed)
    for pool_dict, frac in pools:
        target = max(1, round(max_rows * frac))
        non_empty = [c for c, lst in pool_dict.items() if lst]
        if not non_empty:
            continue
        per_cat = max(1, target // len(non_empty))
        for c in non_empty:
            lst = list(pool_dict[c])
            if len(lst) > per_cat:
                rng.shuffle(lst)
                pool_dict[c] = lst[:per_cat]


def _train_rl_wasmtime_grpo_stage(
    *,
    binary: Path,
    dec: Any,
    source_model: str,
    cache_dir: Path,
    train_corpus: dict[str, list[dict[str, Any]]],
    train_comp: dict[str, list[dict[str, Any]]],
    train_algo: dict[str, list[dict[str, Any]]],
    val_rows: list[dict[str, Any]],
    long_val_rows: list[dict[str, Any]],
    h14_map: dict[str, np.ndarray],
    cases_idx: dict[tuple[int, str], tuple[list[dict[str, Any]], list[str], int | None]],
    rl_rounds: int,
    rl_prompts: int,
    rl_group_size: int,
    rl_temp: float,
    rl_beta_kl: float,
    rl_lr: float,
    rl_anchor_weight: float = 0.35,
    ood_rl_rows: list[dict[str, Any]] | None = None,
    seed: int = 9100,
) -> dict[str, Any]:
    """Stage 1.5 Wasmtime Twin-Oracle Online RL (exact-masked GRPO + forward KL + ReST-EM)."""
    ref_dec = DirectLatentWasmDecoderMLX(
        d_in=int(dec.d_in),
        d_model=int(dec.d_model),
        n_layers=int(dec.n_layers),
        n_heads=int(dec.n_heads),
        d_ff=int(dec.d_ff),
        vocab_size=int(dec.vocab_size),
        max_seq_len=int(dec.max_seq_len),
        max_enc_len=int(dec.max_enc_len),
        max_sigs=int(dec.max_sigs),
        dropout=0.0,
    )
    init_weights = {k: np.array(v) for k, v in _flatten_params(dec.parameters()).items()}
    ref_dec.load_weights([(k, mx.array(v)) for k, v in init_weights.items()])
    mx.eval(ref_dec.parameters())
    init_vm = _eval_validation_teacher_forced(dec, val_rows, h14_map)
    init_val_acc = float(init_vm["val_token_acc"])
    best_weights = dict(init_weights)
    best_score: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    best_round = 0

    anchor_pool: list[dict[str, Any]] = (
        [r for lst in train_algo.values() for r in lst]
        + [r for lst in train_comp.values() for r in lst]
        + [r for lst in train_corpus.values() for r in lst]
    )

    if ood_rl_rows:
        strata: dict[str, list[dict[str, Any]]] = {
            "multi_loop_long": [],
            "iter_loops_classic": [],
            "mbpp_bitwise_math": [],
            "slice_mem_loops": [],
            "comp_dag": [],
            "anchors": [],
        }
        weights_map: dict[str, float] = {
            "multi_loop_long": 0.25,
            "iter_loops_classic": 0.20,
            "mbpp_bitwise_math": 0.15,
            "slice_mem_loops": 0.12,
            "comp_dag": 0.13,
            "anchors": 0.15,
        }
        seen_rl_keys: set[tuple[str, tuple[int, ...]]] = set()
        for r in ood_rl_rows:
            p = str(r.get("prompt", ""))
            if p not in h14_map:
                continue
            k = (p, tuple(int(x) for x in r["ids"]))
            if k in seen_rl_keys:
                continue
            entry = _normalize_rl_entry(r, cases_idx)
            if entry is None:
                continue
            seen_rl_keys.add(k)
            fam = str(r.get("family", ""))
            if fam in strata and fam != "anchors":
                strata[fam].append(entry)
            else:
                strata["anchors"].append(entry)
        for r in anchor_pool:
            p = str(r.get("prompt", ""))
            if p not in h14_map:
                continue
            k = (p, tuple(int(x) for x in r["ids"]))
            if k in seen_rl_keys:
                continue
            entry = _normalize_rl_entry(r, cases_idx)
            if entry is None:
                continue
            seen_rl_keys.add(k)
            strata["anchors"].append(entry)
    else:
        strata = {
            "long_loops": [],
            "classic_and_mem": [],
            "comp_dag": [],
            "anchors": [],
        }
        weights_map = {
            "long_loops": 0.30,
            "classic_and_mem": 0.30,
            "comp_dag": 0.25,
            "anchors": 0.15,
        }
        seen_rl_keys = set()
        for r in anchor_pool:
            p = str(r.get("prompt", ""))
            if p not in h14_map:
                continue
            k = (p, tuple(int(x) for x in r["ids"]))
            if k in seen_rl_keys:
                continue
            entry = _normalize_rl_entry(r, cases_idx)
            if entry is None:
                continue
            seen_rl_keys.add(k)
            cat = str(r.get("category", ""))
            has_dag = bool(entry["helpers"]) or bool(entry["imports"])
            if cat == "loop_i32" and len(r["ids"]) > 48:
                strata["long_loops"].append(entry)
            elif has_dag:
                strata["comp_dag"].append(entry)
            elif cat in ("loop_i32", "memory_i32"):
                strata["classic_and_mem"].append(entry)
            else:
                strata["anchors"].append(entry)

    strata_counts = {k: len(v) for k, v in strata.items()}
    print(
        f"Stage 1.5 RL strata ready (twin-verified, init_val_tok={init_val_acc:.4f}): {strata_counts}"
    )

    opt = optim.AdamW(learning_rate=rl_lr, weight_decay=0.01)
    rng = random.Random(seed)
    rest_em_rows: list[dict[str, Any]] = []
    seen_rest_em: set[tuple[str, tuple[int, ...]]] = set()
    vocab_size = int(dec.vocab_size)
    neg_inf_mask = mx.array(-1e9, dtype=mx.float32)

    def loss_fn(
        m: Any,
        g_h: mx.array,
        g_km: mx.array,
        g_sig: mx.array,
        g_inp: mx.array,
        g_tgt: mx.array,
        g_tmask: mx.array,
        g_vmask: mx.array,
        g_old: mx.array,
        g_ref_p: mx.array,
        g_adv: mx.array,
        a_h: mx.array,
        a_km: mx.array,
        a_sig: mx.array,
        a_inp: mx.array,
        a_tgt: mx.array,
        a_tmask: mx.array,
    ) -> mx.array:
        cur_logits, _ = m(g_h, g_km, g_sig, g_inp, training=True)
        cur_logits = mx.where(g_vmask, cur_logits, neg_inf_mask)
        cur_lp = cur_logits - mx.logsumexp(cur_logits, axis=-1, keepdims=True)
        cur_tok_lp = mx.take_along_axis(cur_lp, g_tgt[:, :, None], axis=-1).squeeze(-1)
        ratio = mx.exp(mx.clip(cur_tok_lp - g_old, -5.0, 5.0))
        adv_2d = g_adv[:, None]
        pg1 = ratio * adv_2d
        pg2 = mx.clip(ratio, 0.8, 1.2) * adv_2d
        tok_denom = mx.maximum(mx.sum(g_tmask), 1.0)
        pg_loss = -mx.sum(mx.minimum(pg1, pg2) * g_tmask) / tok_denom

        p_ref = g_ref_p.astype(mx.float32)
        log_p_ref = mx.log(mx.maximum(p_ref, 1e-8))
        kl_terms = mx.where(g_vmask, p_ref * (log_p_ref - cur_lp), 0.0)
        kl_tok = mx.sum(kl_terms, axis=-1)
        kl_loss = mx.sum(kl_tok * g_tmask) / tok_denom

        a_logits, a_sig_logits = m(a_h, a_km, a_sig, a_inp, training=True)
        a_lp = a_logits - mx.logsumexp(a_logits, axis=-1, keepdims=True)
        a_nll = -mx.take_along_axis(a_lp, a_tgt[:, :, None], axis=-1).squeeze(-1)
        a_smooth = -mx.mean(a_lp, axis=-1)
        a_tok_loss = mx.sum((0.98 * a_nll + 0.02 * a_smooth) * a_tmask) / mx.maximum(
            mx.sum(a_tmask), 1.0
        )
        a_sig_ce = nn.losses.cross_entropy(a_sig_logits, a_sig, reduction="mean")
        anchor_ce = a_tok_loss + 0.25 * a_sig_ce
        return pg_loss + rl_beta_kl * kl_loss + rl_anchor_weight * anchor_ce

    loss_and_grad = nn.value_and_grad(dec, loss_fn)
    state = [dec.state, opt.state]

    def step_fn(
        g_h: mx.array,
        g_km: mx.array,
        g_sig: mx.array,
        g_inp: mx.array,
        g_tgt: mx.array,
        g_tmask: mx.array,
        g_vmask: mx.array,
        g_old: mx.array,
        g_ref_p: mx.array,
        g_adv: mx.array,
        a_h: mx.array,
        a_km: mx.array,
        a_sig: mx.array,
        a_inp: mx.array,
        a_tgt: mx.array,
        a_tmask: mx.array,
    ) -> mx.array:
        loss, grads = loss_and_grad(
            dec,
            g_h,
            g_km,
            g_sig,
            g_inp,
            g_tgt,
            g_tmask,
            g_vmask,
            g_old,
            g_ref_p,
            g_adv,
            a_h,
            a_km,
            a_sig,
            a_inp,
            a_tgt,
            a_tmask,
        )
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        opt.update(dec, grads)
        return loss

    round_logs: list[dict[str, Any]] = []
    masked_logp_parity_max_diff: float | None = None
    masked_logp_parity_mean_diff: float | None = None
    t_rl_start = time.perf_counter()

    active_weights = {s_name: frac for s_name, frac in weights_map.items() if strata.get(s_name)}
    active_total = sum(active_weights.values()) or 1.0
    norm_weights = {s_name: frac / active_total for s_name, frac in active_weights.items()}

    for rnd in range(1, rl_rounds + 1):
        t_rnd = time.perf_counter()
        round_ckpt = cache_dir / f"direct_latent_decoder_7b_rl_r{rnd}.safetensors"
        _save_direct_checkpoint(
            dec,
            round_ckpt,
            source_model=source_model,
            source_layer=f"layer_{FLAGSHIP_LAYER_END}_rl_r{rnd}",
        )

        sampled: list[tuple[str, dict[str, Any]]] = []
        for s_name, frac in norm_weights.items():
            s_pool = strata[s_name]
            k_take = max(1, round(rl_prompts * frac))
            if k_take <= len(s_pool):
                chosen = rng.sample(s_pool, k=k_take)
            else:
                chosen = rng.choices(s_pool, k=k_take)
            for item in chosen:
                sampled.append((s_name, item))
        rng.shuffle(sampled)

        def _rollout_one(
            dc: _DualEvalClient,
            idx: int,
            pair: tuple[str, dict[str, Any]],
            _ckpt: Path = round_ckpt,
            _rnd: int = rnd,
        ) -> dict[str, Any]:
            s_name, entry = pair
            row = entry["row"]
            p = str(row["prompt"])
            h_f16 = h14_map[p][-FLAGSHIP_MAX_ENC_LEN:]
            is_long = len(row["ids"]) > 48
            is_comp = bool(entry["helpers"]) or bool(entry["imports"])
            try:
                out = dc._latent.rollout(
                    h_f16,
                    dtype="f16",
                    adapter_weights=str(_ckpt),
                    param_types=entry["param_types"],
                    result_type=entry["result_type"],
                    locals=entry["locals"],
                    memory_pages=entry["memory_pages"],
                    helpers=entry["helpers"],
                    imports=entry["imports"],
                    n_particles=max(0, rl_group_size - 1),
                    temperature=rl_temp,
                    seed=seed + _rnd * 10000 + idx,
                    include_masks=True,
                ).get("result")
            except Exception:
                out = {}
            cands = out.get("candidates") if isinstance(out, dict) else None
            if not isinstance(cands, list) or not cands:
                return {
                    "stratum": s_name,
                    "entry": entry,
                    "sig_id": int(row["sig_id"]),
                    "is_long": is_long,
                    "is_comp": is_comp,
                    "rewards": [],
                    "trajs": [],
                    "exact_hits": 0,
                    "any_exact": False,
                    "self_passes": [],
                }
            sig_id = int(out.get("sig_id", row["sig_id"]))
            ref_len = max(1, len(row["ids"]))
            eval_cache: dict[tuple[int, ...], tuple[float, bool, list[int]]] = {}
            rewards: list[float] = []
            cand_records: list[tuple[list[int], float, np.ndarray, float]] = []
            self_passes: list[list[int]] = []
            seen_sp: set[tuple[int, ...]] = set()
            exact_hits = 0
            any_exact = False
            for c in cands:
                toks = [int(t) for t in (c.get("tokens") or [])]
                raw_masks = c.get("masks_u32")
                if (
                    not toks
                    or len(toks) > FLAGSHIP_MAX_SEQ_LEN
                    or not isinstance(raw_masks, list)
                    or len(raw_masks) != len(toks)
                ):
                    continue
                vmask = _unpack_masks_u32(raw_masks, vocab_size)
                rust_avg_lp = float(c.get("avg_logp", 0.0))
                tkey = tuple(toks)
                if tkey not in eval_cache:
                    mod = c.get("module")
                    if not isinstance(mod, dict):
                        eval_cache[tkey] = (0.0, False, toks)
                    else:
                        passed, total, any_ok = _score_candidate_cases_wasmtime(
                            dc._mcp, mod, entry["cases"]
                        )
                        if not any_ok or total == 0:
                            rw = 0.0
                            is_ex = False
                        else:
                            pr = float(passed) / float(total)
                            is_ex = passed == total
                            if is_ex:
                                compact = len(toks) <= max(ref_len + 4, int(1.25 * ref_len))
                                rw = 1.0 + (0.10 if compact else 0.03)
                            else:
                                rw = pr
                        eval_cache[tkey] = (rw, is_ex, toks)
                rw, is_ex, _ = eval_cache[tkey]
                rewards.append(rw)
                cand_records.append((toks, rw, vmask, rust_avg_lp))
                if is_ex:
                    exact_hits += 1
                    any_exact = True
                    if tkey not in seen_sp:
                        seen_sp.add(tkey)
                        self_passes.append(toks)
            trajs: list[dict[str, Any]] = []
            if len(rewards) >= 2:
                r_arr = np.asarray(rewards, dtype=np.float32)
                std_r = float(np.std(r_arr))
                if std_r >= 1e-4:
                    mean_r = float(np.mean(r_arr))
                    for toks, rw, vmask, rust_avg_lp in cand_records:
                        adv = float(np.clip((rw - mean_r) / (std_r + 1e-4), -3.0, 3.0))
                        trajs.append(
                            {
                                "prompt": p,
                                "sig_id": sig_id,
                                "ids": toks,
                                "adv": adv,
                                "vmask": vmask,
                                "rust_avg_logp": rust_avg_lp,
                            }
                        )
            return {
                "stratum": s_name,
                "entry": entry,
                "sig_id": sig_id,
                "is_long": is_long,
                "is_comp": is_comp,
                "rewards": rewards,
                "trajs": trajs,
                "exact_hits": exact_hits,
                "any_exact": any_exact,
                "self_passes": self_passes,
            }

        roll_out = parallel_eval_tasks(
            sampled, _rollout_one, client_factory=lambda: _DualEvalClient(binary), max_workers=6
        )

        round_trajs: list[dict[str, Any]] = []
        all_rewards: list[float] = []
        tot_exact = 0
        tot_cands = 0
        long_hits = 0
        long_cnt = 0
        comp_hits = 0
        comp_cnt = 0
        new_rest = 0
        for rec in roll_out:
            if rec["is_long"]:
                long_cnt += 1
                if rec["any_exact"]:
                    long_hits += 1
            if rec["is_comp"]:
                comp_cnt += 1
                if rec["any_exact"]:
                    comp_hits += 1
            all_rewards.extend(rec["rewards"])
            tot_exact += int(rec["exact_hits"])
            tot_cands += len(rec["rewards"])
            round_trajs.extend(rec["trajs"])
            base_row = rec["entry"]["row"]
            p = str(base_row["prompt"])
            for sp_toks in rec["self_passes"]:
                sk = (p, tuple(sp_toks))
                if sk not in seen_rest_em:
                    seen_rest_em.add(sk)
                    sp_copy = dict(base_row)
                    sp_copy["ids"] = list(sp_toks)
                    sp_copy["sig_id"] = int(rec["sig_id"])
                    rest_em_rows.append(sp_copy)
                    new_rest += 1

        if round_trajs:
            parity_diffs: list[float] = []
            for s in range(0, len(round_trajs), 32):
                chunk = round_trajs[s : s + 32]
                c_h, c_km, c_sig, c_inp, c_tgt, _ = _pack_decoder_batch(
                    chunk, h14_map, dec.max_enc_len, dec.max_seq_len
                )
                c_seq_len = int(c_tgt.shape[1])
                c_vmask_np = np.ones((len(chunk), c_seq_len, vocab_size), dtype=bool)
                for j, item in enumerate(chunk):
                    ln = len(item["ids"])
                    c_vmask_np[j, :ln, :] = item["vmask"][:ln, :]
                c_vmask = mx.array(c_vmask_np, dtype=mx.bool_)

                old_logits, _ = dec(c_h, c_km, c_sig, c_inp, training=False)
                old_logits = mx.where(c_vmask, old_logits, neg_inf_mask)
                old_lp_all = old_logits - mx.logsumexp(old_logits, axis=-1, keepdims=True)
                old_tok_lp = mx.take_along_axis(old_lp_all, c_tgt[:, :, None], axis=-1).squeeze(-1)

                ref_logits, _ = ref_dec(c_h, c_km, c_sig, c_inp, training=False)
                ref_logits = mx.where(c_vmask, ref_logits, neg_inf_mask)
                ref_p_all = mx.softmax(ref_logits, axis=-1).astype(mx.float16)
                mx.eval(old_tok_lp, ref_p_all)
                old_np = np.asarray(old_tok_lp, dtype=np.float32)
                ref_np = np.asarray(ref_p_all, dtype=np.float16)
                for j, item in enumerate(chunk):
                    ln = len(item["ids"])
                    item["old_lp"] = old_np[j, :ln].copy()
                    item["ref_probs"] = ref_np[j, :ln, :].copy()
                    if rnd == 1:
                        mlx_avg_lp = float(np.mean(old_np[j, :ln]))
                        parity_diffs.append(abs(mlx_avg_lp - float(item["rust_avg_logp"])))

            if rnd == 1 and parity_diffs:
                masked_logp_parity_max_diff = round(float(max(parity_diffs)), 6)
                masked_logp_parity_mean_diff = round(float(np.mean(parity_diffs)), 6)
                print(
                    f"  [stage1.5_rl] exact_mask_parity: max_diff={masked_logp_parity_max_diff:.6f} "
                    f"mean_diff={masked_logp_parity_mean_diff:.6f} (n={len(parity_diffs)})"
                )
                if masked_logp_parity_max_diff >= 0.05:
                    raise RuntimeError(
                        f"Masked logp parity check failed: max_diff={masked_logp_parity_max_diff} >= 0.05"
                    )

            rl_batch = min(32, len(round_trajs))
            rl_losses: list[float] = []
            for _ep in range(2):
                shuf = list(round_trajs)
                rng.shuffle(shuf)
                prev_loss: mx.array | None = None
                for s in range(0, len(shuf) - rl_batch + 1, rl_batch):
                    g_batch = shuf[s : s + rl_batch]
                    a_batch: list[dict[str, Any]] = []
                    for _ in range(len(g_batch)):
                        if rest_em_rows and rng.random() < 0.5:
                            a_batch.append(rng.choice(rest_em_rows))
                        else:
                            a_batch.append(rng.choice(anchor_pool))
                    g_h, g_km, g_sig, g_inp, g_tgt, g_tmask = _pack_decoder_batch(
                        g_batch, h14_map, dec.max_enc_len, dec.max_seq_len
                    )
                    g_seq_len = int(g_tgt.shape[1])
                    g_vmask_np = np.ones((len(g_batch), g_seq_len, vocab_size), dtype=bool)
                    g_old_np = np.zeros((len(g_batch), g_seq_len), dtype=np.float32)
                    g_ref_np = np.full(
                        (len(g_batch), g_seq_len, vocab_size),
                        1.0 / float(vocab_size),
                        dtype=np.float16,
                    )
                    for i, item in enumerate(g_batch):
                        ln = min(len(item["ids"]), g_seq_len)
                        g_vmask_np[i, :ln, :] = item["vmask"][:ln, :]
                        g_old_np[i, :ln] = item["old_lp"][:ln]
                        g_ref_np[i, :ln, :] = item["ref_probs"][:ln, :]
                    g_adv = mx.array([float(item["adv"]) for item in g_batch], dtype=mx.float32)
                    a_h, a_km, a_sig, a_inp, a_tgt, a_tmask = _pack_decoder_batch(
                        a_batch, h14_map, dec.max_enc_len, dec.max_seq_len
                    )
                    if prev_loss is not None:
                        rl_losses.append(float(prev_loss.item()))
                    loss = step_fn(
                        g_h,
                        g_km,
                        g_sig,
                        g_inp,
                        g_tgt,
                        g_tmask,
                        mx.array(g_vmask_np, dtype=mx.bool_),
                        mx.array(g_old_np, dtype=mx.float32),
                        mx.array(g_ref_np, dtype=mx.float16),
                        g_adv,
                        a_h,
                        a_km,
                        a_sig,
                        a_inp,
                        a_tgt,
                        a_tmask,
                    )
                    mx.async_eval(state, loss)
                    prev_loss = loss
                if prev_loss is not None:
                    rl_losses.append(float(prev_loss.item()))
            mean_loss = float(np.mean(rl_losses)) if rl_losses else 0.0
        else:
            mean_loss = 0.0

        for item in round_trajs:
            item.pop("old_lp", None)
            item.pop("ref_probs", None)
            item.pop("vmask", None)
        if round_ckpt.is_file():
            round_ckpt.unlink()
        mx.clear_cache()

        vm = _eval_validation_teacher_forced(dec, val_rows, h14_map)
        lvm = (
            _eval_validation_teacher_forced(dec, long_val_rows, h14_map)
            if long_val_rows
            else {"val_token_acc": 0.0}
        )
        mean_rw = float(np.mean(all_rewards)) if all_rewards else 0.0
        exact_rate = tot_exact / max(tot_cands, 1)
        long_ex = long_hits / max(long_cnt, 1)
        comp_ex = comp_hits / max(comp_cnt, 1)
        cand_rnd_score = (mean_rw, exact_rate, float(vm["val_token_acc"]))
        kept_best = False
        if float(vm["val_token_acc"]) >= init_val_acc - 0.02 and cand_rnd_score > best_score:
            best_score = cand_rnd_score
            best_round = rnd
            best_weights = {k: np.array(v) for k, v in _flatten_params(dec.parameters()).items()}
            kept_best = True
        rnd_sec = time.perf_counter() - t_rnd
        print(
            f"  [stage1.5_rl] rnd={rnd}/{rl_rounds} loss={mean_loss:.4f} "
            f"mean_rw={mean_rw:.3f} cand_exact={exact_rate:.3f} "
            f"long_any={long_ex:.3f} comp_any={comp_ex:.3f} "
            f"trajs={len(round_trajs)} rest_em={len(rest_em_rows)} (+{new_rest}) "
            f"val_tok={vm['val_token_acc']:.4f} val_long={lvm['val_token_acc']:.4f} "
            f"{'[best]' if kept_best else ''} ({rnd_sec:.1f}s)"
        )
        round_logs.append(
            {
                "round": rnd,
                "loss": round(mean_loss, 4),
                "mean_reward": round(mean_rw, 4),
                "candidate_exact_rate": round(exact_rate, 4),
                "long_prompt_any_exact": round(long_ex, 4),
                "comp_prompt_any_exact": round(comp_ex, 4),
                "grpo_trajectories": len(round_trajs),
                "unique_rest_em_total": len(rest_em_rows),
                "val_token_acc": vm["val_token_acc"],
                "val_long_token_acc": lvm["val_token_acc"],
                "round_seconds": round(rnd_sec, 2),
                "is_best_round": kept_best,
            }
        )

    if best_round > 0:
        dec.load_weights([(k, mx.array(v)) for k, v in best_weights.items()])
        mx.eval(dec.parameters())
        print(f"Restored best Stage 1.5 RL checkpoint from round {best_round}.")

    del ref_dec
    gc.collect()
    mx.clear_cache()
    return {
        "strata_counts": strata_counts,
        "masked_logp_parity_max_diff": masked_logp_parity_max_diff,
        "masked_logp_parity_mean_diff": masked_logp_parity_mean_diff,
        "best_round": best_round,
        "init_val_token_acc": init_val_acc,
        "rounds": round_logs,
        "unique_rest_em_total": len(rest_em_rows),
        "train_seconds": round(time.perf_counter() - t_rl_start, 2),
    }


def _evaluate_turn1_feedback_general(
    client: _DualEvalClient,
    *,
    h_f16: np.ndarray,
    dec_path: Path,
    param_types: list[str],
    result_type: str,
    pub_cases: list[dict[str, Any]],
    locs: list[str] | None,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
    memory_pages: int | None,
    effort: str = "fast",
) -> tuple[bool, dict[str, Any] | None, float, np.ndarray, np.ndarray]:
    try:
        res = client._latent.synth(
            h_f16,
            dtype="f16",
            adapter_weights=str(dec_path),
            param_types=param_types,
            result_type=result_type,
            locals=locs if locs else None,
            helpers=helpers if helpers else None,
            imports=imports if imports else None,
            memory_pages=memory_pages,
            effort=effort,
            budget_ms=2500,
        ).get("result")
    except Exception:
        res = {}
    mod = res.get("module") if isinstance(res, dict) else None
    valid = isinstance(mod, dict)

    obs_cases: list[dict[str, Any]] = []
    hits = 0
    for hc in pub_cases:
        if valid:
            assert isinstance(mod, dict)
            run_kwargs: dict[str, Any] = {
                "ir": mod,
                "typed_args": hc["args"],
                "memory_hex": hc.get("memory_hex"),
                "fuel": 200_000,
            }
            if mod.get("imports"):
                run_kwargs["link_builtin"] = True
            exp_mem = hc.get("expect_memory_hex")
            if exp_mem is not None:
                run_kwargs["expect_memory_hex"] = exp_mem
                run_kwargs["read_memory_len"] = max(8, len(str(exp_mem)) // 2)
            try:
                run_out = client._mcp.run(**run_kwargs)
            except Exception:
                run_out = {}
            got = run_out.get("result_scalar") if run_out.get("ok") else None
            mem_ok = True if exp_mem is None else bool(run_out.get("matched_expect", False))
        else:
            got = None
            mem_ok = False
        if isinstance(got, dict) and _scalar_matches(got, hc["expect"]) and mem_ok:
            hits += 1
        expect_obs = (
            got
            if isinstance(got, dict)
            and got.get("type") in ("i32", "i64", "f32")
            and got.get("value") is not None
            else _fallback_zero_scalar(result_type)
        )
        obs_case: dict[str, Any] = {"args": hc["args"], "expect": expect_obs}
        if hc.get("memory_hex"):
            obs_case["memory_hex"] = hc["memory_hex"]
        obs_cases.append(obs_case)

    has_mem = memory_pages is not None or any(bool(c.get("memory_hex")) for c in pub_cases)
    has_locs = bool(locs)
    obs_feats, obs_mask = encode_typed_pairs_v2_np(
        len(param_types), result_type, obs_cases, has_memory=has_mem, has_locals=has_locs
    )
    spec_feats, spec_mask = encode_typed_pairs_v2_np(
        len(param_types), result_type, pub_cases, has_memory=has_mem, has_locals=has_locs
    )
    pass_rate = float(hits) / float(max(len(pub_cases), 1))
    return (
        valid,
        mod,
        pass_rate,
        np.stack([obs_feats, spec_feats], axis=0),
        np.stack([obs_mask, spec_mask], axis=0),
    )


def _eval_turn2_suite(
    *,
    name: str,
    binary: Path,
    dec_path: Path,
    enc: Any,
    fb_proj: LatentFeedbackProjectorMLX,
    t2_lora: QwenMidLoraBlocks,
    ext: Qwen25CoderExtractor,
    tasks: list[dict[str, Any]],
    h10_map: dict[str, np.ndarray],
    h14_t1_map: dict[str, np.ndarray],
    probe_counts: tuple[int, ...],
) -> dict[str, Any]:
    sigs_np = np.asarray([int(t["sig_id"]) for t in tasks], dtype=np.int32)
    reports: dict[str, Any] = {}

    for n_probes in probe_counts:

        def _collect_t1(
            dc: _DualEvalClient, _i: int, t: dict[str, Any], _n: int = n_probes
        ) -> tuple[bool, float, np.ndarray, np.ndarray]:
            prompt = str(t["prompt"])
            h_seq = h14_t1_map[prompt][-FLAGSHIP_MAX_ENC_LEN:]
            pub_src = list(t.get("public_cases") or [])
            pub_src = list(t["hidden_cases"])[:_n] if len(pub_src) < _n else pub_src[:_n]
            t1_valid, t1_mod, pr, obs_f_s, obs_m_s = _evaluate_turn1_feedback_general(
                dc,
                h_f16=h_seq,
                dec_path=dec_path,
                param_types=list(t["param_types"]),
                result_type=str(t["result_type"]),
                pub_cases=pub_src,
                locs=list(t["locals"]) if t.get("locals") else None,
                helpers=list(t["helpers"]) if t.get("helpers") else None,
                imports=list(t["imports"]) if t.get("imports") else None,
                memory_pages=t.get("memory_pages"),
                effort="fast",
            )
            t1_ok = (
                t1_valid
                and isinstance(t1_mod, dict)
                and _check_algo_cases(dc._mcp, t1_mod, list(t["hidden_cases"]))
            )
            return t1_ok, pr, obs_f_s, obs_m_s

        t1_raw = parallel_eval_tasks(
            tasks, _collect_t1, client_factory=lambda: _DualEvalClient(binary), max_workers=6
        )
        p_feats = np.stack([r[2] for r in t1_raw], axis=0)
        p_masks = np.stack([r[3] for r in t1_raw], axis=0)
        z_obs_all, z_spec_all = _encode_obs_spec_batch(enc, p_feats, p_masks, sigs_np)

        h14_t2_list: list[np.ndarray] = []
        proj_ms: list[float] = []
        for idx, t in enumerate(tasks):
            t0 = time.perf_counter()
            soft = fb_proj(
                mx.array(z_obs_all[idx : idx + 1], dtype=mx.float32),
                mx.array(z_spec_all[idx : idx + 1], dtype=mx.float32),
                mx.array([float(t1_raw[idx][1])], dtype=mx.float32),
            )[0]
            h14_t2 = _forward_lora_injected_h12(
                t2_lora, ext, h10_map[str(t["prompt"])][-FLAGSHIP_MAX_ENC_LEN:], soft
            )
            proj_ms.append((time.perf_counter() - t0) * 1000.0)
            h14_t2_list.append(h14_t2)

        def _eval_t2(
            dc: _DualEvalClient,
            idx: int,
            t: dict[str, Any],
            _n: int = n_probes,
            _t1: list[tuple[bool, float, np.ndarray, np.ndarray]] = t1_raw,
            _h2: list[np.ndarray] = h14_t2_list,
        ) -> tuple[bool, bool, bool, bool, bool]:
            if _t1[idx][0]:
                return True, True, True, False, False
            ptypes = list(t["param_types"])
            rtype = str(t["result_type"])
            pub = list(t.get("public_cases") or [])
            pub = list(t["hidden_cases"])[:_n] if len(pub) < _n else pub[:_n]
            locs = list(t["locals"]) if t.get("locals") else None
            helps = list(t["helpers"]) if t.get("helpers") else None
            imps = list(t["imports"]) if t.get("imports") else None
            mpages = t.get("memory_pages")
            h_in = _h2[idx]
            try:
                r_pure = dc._latent.synth(
                    h_in,
                    dtype="f16",
                    adapter_weights=str(dec_path),
                    param_types=ptypes,
                    result_type=rtype,
                    locals=locs,
                    helpers=helps,
                    imports=imps,
                    memory_pages=mpages,
                    effort="fast",
                    budget_ms=2500,
                ).get("result")
            except Exception:
                r_pure = {}
            m_pure = r_pure.get("module") if isinstance(r_pure, dict) else None
            pure_ok = isinstance(m_pure, dict) and _check_algo_cases(
                dc._mcp, m_pure, list(t["hidden_cases"])
            )
            try:
                r_cl = dc._latent.synth(
                    h_in,
                    dtype="f16",
                    adapter_weights=str(dec_path),
                    typed_cases=pub,
                    param_types=ptypes,
                    result_type=rtype,
                    locals=locs,
                    helpers=helps,
                    imports=imps,
                    memory_pages=mpages,
                    effort="thorough",
                    budget_ms=2500,
                ).get("result")
            except Exception:
                r_cl = {}
            m_cl = r_cl.get("module") if isinstance(r_cl, dict) else None
            cl_ok = isinstance(m_cl, dict) and _check_algo_cases(
                dc._mcp, m_cl, list(t["hidden_cases"])
            )
            return False, pure_ok, cl_ok, pure_ok, cl_ok

        out = parallel_eval_tasks(
            tasks, _eval_t2, client_factory=lambda: _DualEvalClient(binary), max_workers=6
        )
        t1_hits = sum(1 for a, _, _, _, _ in out if a)
        t2_pure = sum(1 for _, b, _, _, _ in out if b)
        t2_cl = sum(1 for _, _, c, _, _ in out if c)
        reports[f"probes_{n_probes}"] = {
            "suite": name,
            "tasks": len(tasks),
            "turn1_solved": t1_hits,
            "turn2_pure_neural_solved": t2_pure,
            "turn2_pure_rate": round(t2_pure / max(len(tasks), 1), 4),
            "turn2_fixed_over_turn1": sum(1 for _, _, _, d, _ in out if d),
            "turn2_closed_loop_solved": t2_cl,
            "turn2_closed_rate": round(t2_cl / max(len(tasks), 1), 4),
            "in_llm_forward_median_ms": round(float(np.median(proj_ms)) if proj_ms else 0.0, 2),
            "code_tokens_emitted": 0,
        }
    return reports


def _eval_qwen7b_python_algo(
    ext: Qwen25CoderExtractor,
    algo_tasks: list[dict[str, Any]],
    *,
    n_public: int = 4,
) -> dict[str, Any]:
    """Evaluate unmodified Raw 7B Python (Turn-1 & Turn-2, n=4) on standalone scalar/loop tasks."""
    scalar_tasks = [
        t
        for t in algo_tasks
        if t.get("memory_pages") is None and not t.get("imports") and not t.get("helpers")
    ]
    res_scalar = _eval_qwen_python_2turn(ext, scalar_tasks, n_public=n_public)
    return {
        "evaluated_scalar_tasks": len(scalar_tasks),
        "total_algo_tasks": len(algo_tasks),
        "turn1_solved": int(res_scalar["turn1_solved"]),
        "turn1_scalar_rate": round(int(res_scalar["turn1_solved"]) / max(len(scalar_tasks), 1), 4),
        "turn1_overall_rate": round(int(res_scalar["turn1_solved"]) / max(len(algo_tasks), 1), 4),
        "turn2_solved": int(res_scalar["turn2_solved"]),
        "turn2_scalar_rate": round(int(res_scalar["turn2_solved"]) / max(len(scalar_tasks), 1), 4),
        "turn2_overall_rate": round(int(res_scalar["turn2_solved"]) / max(len(algo_tasks), 1), 4),
        "mean_total_code_tokens": res_scalar["mean_total_code_tokens"],
        "median_ms": res_scalar["median_ms"],
        "note": (
            "Standalone Python evaluation covers all 100 scalar/loop AlgoBench_v1 tasks "
            "(families 1-5); linear-memory slice/host-import families (60 tasks) require Wasm memory/host."
        ),
    }


def _save_stage12_summary(tag: str, rep: dict[str, Any]) -> None:
    p = rep["plb_and_order"]
    sf, st = rep["slice_comp_fast"], rep["slice_comp_thorough"]
    af, at = rep["algo_fast"], rep["algo_thorough"]
    print(
        f"{tag}: fast PLB={p['fast']['zero_shot_solved']}/40 Ord={p['fast']['order_sensitivity_solved']}/20 "
        f"Slice={sf['slice_solved']}/16 Comp={sf['comp_solved']}/20 "
        f"Algo={af['solved']}/160 (long={af['long_gt_48']['solved']}/{af['long_gt_48']['total']}, {af['median_ms']}ms)"
    )
    print(
        f"{tag}: thorough PLB={p['thorough']['zero_shot_solved']}/40 Ord={p['thorough']['order_sensitivity_solved']}/20 "
        f"Slice={st['slice_solved']}/16 Comp={st['comp_solved']}/20 "
        f"Algo={at['solved']}/160 (long={at['long_gt_48']['solved']}/{at['long_gt_48']['total']}, {at['median_ms']}ms)"
    )


def _suite_combined_score(rep: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Ranking tuple favoring thorough total + AlgoBench capability + fast total + PLB."""
    p = rep["plb_and_order"]
    st = rep["slice_comp_thorough"]
    sf = rep["slice_comp_fast"]
    af = rep["algo_fast"]
    at = rep["algo_thorough"]
    th_sum = (
        int(at["solved"])
        + int(p["thorough"]["zero_shot_solved"])
        + int(p["thorough"]["order_sensitivity_solved"])
        + int(st["slice_solved"])
        + int(st["comp_solved"])
    )
    fast_sum = (
        int(af["solved"])
        + int(p["fast"]["zero_shot_solved"])
        + int(p["fast"]["order_sensitivity_solved"])
        + int(sf["slice_solved"])
        + int(sf["comp_solved"])
    )
    return (
        th_sum,
        int(at["long_gt_48"]["solved"]),
        int(at["solved"]) + int(af["solved"]),
        fast_sum,
        int(p["thorough"]["zero_shot_solved"]),
    )


def _stage_to_eff_map(
    seq_map: dict[str, np.ndarray],
    prompts: list[str],
    lora: QwenMidLoraBlocks | None,
    extractor: Qwen25CoderExtractor | None,
) -> dict[str, np.ndarray]:
    if lora is None or extractor is None:
        return {p: seq_map[p] for p in prompts if p in seq_map}
    out_map: dict[str, np.ndarray] = {}
    for p in prompts:
        if p not in seq_map:
            continue
        arr = seq_map[p][-FLAGSHIP_MAX_ENC_LEN:].astype(np.float32)
        h = lora(mx.array(arr[None, :, :], dtype=mx.float32), None, extractor)[0]
        mx.eval(h)
        out_map[p] = np.array(h.astype(mx.float16), copy=False)
    return out_map


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Flagship Qwen2.5-Coder-7B VectorCompiler stack"
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_7B_DIR)
    parser.add_argument("--model-name", type=str, default=FLAGSHIP_MODEL_NAME)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--d-model", type=int, default=FLAGSHIP_DEFAULT_D_MODEL)
    parser.add_argument("--n-layers", type=int, default=FLAGSHIP_DEFAULT_N_LAYERS)
    parser.add_argument("--n-heads", type=int, default=FLAGSHIP_DEFAULT_N_HEADS)
    parser.add_argument("--d-ff", type=int, default=FLAGSHIP_DEFAULT_D_FF)
    parser.add_argument("--batch-size-s1", type=int, default=48)
    parser.add_argument("--epochs-stage1", type=int, default=32)
    parser.add_argument("--epochs-stage2", type=int, default=8)
    parser.add_argument("--epochs-stage3", type=int, default=14)
    parser.add_argument("--lr-stage1", type=float, default=8e-4)
    parser.add_argument("--lr-stage2", type=float, default=1.8e-4)
    parser.add_argument("--lr-stage3", type=float, default=3e-4)
    parser.add_argument("--rl-rounds", type=int, default=3)
    parser.add_argument("--rl-prompts", type=int, default=360)
    parser.add_argument("--rl-group-size", type=int, default=8)
    parser.add_argument("--rl-temp", type=float, default=0.65)
    parser.add_argument("--rl-beta-kl", type=float, default=0.04)
    parser.add_argument("--rl-lr", type=float, default=1.2e-4)
    parser.add_argument("--rl-anchor-weight", type=float, default=0.35)
    parser.add_argument("--skip-rl", action="store_true")
    parser.add_argument("--run-stage2", action="store_true")
    parser.add_argument("--init-decoder", type=Path, default=None)
    parser.add_argument("--rl-ood-corpus", type=Path, default=None)
    parser.add_argument("--anchor-max-rows", type=int, default=0)
    parser.add_argument("--python-baseline-json", type=Path, default=None)
    parser.add_argument("--distilled-corpus", type=Path, default=None)
    parser.add_argument(
        "--out-results",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "flagship_7b_v11_results.json",
    )
    parser.add_argument("--n-per-cat-s1", type=int, default=4000)
    parser.add_argument("--n-per-cat-s2", type=int, default=1800)
    parser.add_argument("--resume-stage12", action="store_true")
    parser.add_argument("--skip-python-baseline", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Building leak-free 5-suite corpus from {args.corpus_dir}...")
    ds = build_v6_direct_dataset(args.binary, args.corpus_dir)
    plb_suite = ds["plb_suite"]
    order_tasks = ds["order_tasks"]
    slice_suite = ds["slice_suite"]
    comp_suite = ds["comp_suite"]
    slice_pairs = ds["slice_pairs"]
    comp_pairs = ds["comp_pairs"]
    train_corpus = ds["train_corpus"]
    train_comp = ds["train_comp"]
    val_rows = ds["val_rows"]

    algo_suite = json.loads(
        (ROOT / "benchmarks" / "algo_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    algo_tasks = list(algo_suite["tasks"])
    algo_forbidden_prompts = {str(t["prompt"]).strip().lower() for t in algo_tasks}
    algo_forbidden_tokens = {tuple(t.get("ref_tokens") or []) for t in algo_tasks}
    algo_forbidden_digests = {
        str(t["behavior_digest"]) for t in algo_tasks if t.get("behavior_digest")
    }

    filtered_algo_leaks = 0
    for c in list(train_corpus):
        train_corpus[c], d_n = _filter_rows_against_suites(
            train_corpus[c], algo_forbidden_prompts, algo_forbidden_tokens, algo_forbidden_digests
        )
        filtered_algo_leaks += d_n
    for c in list(train_comp):
        train_comp[c], d_n = _filter_rows_against_suites(
            train_comp[c], algo_forbidden_prompts, algo_forbidden_tokens, algo_forbidden_digests
        )
        filtered_algo_leaks += d_n
    val_rows, d_v = _filter_rows_against_suites(
        val_rows, algo_forbidden_prompts, algo_forbidden_tokens, algo_forbidden_digests
    )
    filtered_algo_leaks += d_v

    all_forbidden_prompts = (
        algo_forbidden_prompts
        | {str(t["prompt"]).strip().lower() for t in order_tasks}
        | {
            str(t["prompt"]).strip().lower()
            for k in ("zero_shot_tasks", "disambiguation_tasks")
            for t in plb_suite.get(k, [])
        }
        | {p.strip().lower() for _, p in slice_pairs}
        | {p.strip().lower() for _, p in comp_pairs}
        | {str(r["prompt"]).strip().lower() for lst in train_corpus.values() for r in lst}
        | {str(r["prompt"]).strip().lower() for r in val_rows}
    )
    all_forbidden_tokens = (
        algo_forbidden_tokens
        | {tuple(t.get("token_names") or []) for t in slice_suite["tasks"]}
        | {tuple(t.get("ref_tokens") or []) for t in comp_suite["tasks"]}
        | {tuple(t.get("tok_names") or []) for t in order_tasks}
    )
    raw_algo_by_cat = build_algorithmic_and_long_corpus(
        args.binary, all_forbidden_prompts, all_forbidden_tokens
    )
    raw_dist_comp_by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    distilled_added = 0
    distilled_algo_added = 0
    distilled_comp_added = 0
    if args.distilled_corpus is not None and args.distilled_corpus.is_file():

        def _prog_key(r: dict[str, Any]) -> tuple[tuple[str, ...], str, str]:
            return (
                tuple(r.get("tok_names") or []),
                json.dumps(r.get("helpers") or [], sort_keys=True),
                json.dumps(r.get("imports") or [], sort_keys=True),
            )

        seen_dist_p = {
            str(r["prompt"]).strip().lower()
            for pool_dict in (raw_algo_by_cat, train_comp)
            for lst in pool_dict.values()
            for r in lst
        }
        seen_dist_prog = {
            _prog_key(r)
            for pool_dict in (raw_algo_by_cat, train_comp)
            for lst in pool_dict.values()
            for r in lst
        }
        with args.distilled_corpus.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                pl = str(row.get("prompt", "")).strip().lower()
                tt = tuple(row.get("tok_names") or [])
                dg = str(row.get("digest", ""))
                if not tt or len(tt) > FLAGSHIP_MAX_SEQ_LEN:
                    continue
                if (
                    pl in all_forbidden_prompts
                    or tt in all_forbidden_tokens
                    or (dg and dg in algo_forbidden_digests)
                ):
                    filtered_algo_leaks += 1
                    continue
                pk = _prog_key(row)
                if pl in seen_dist_p or pk in seen_dist_prog:
                    continue
                cat = str(row["category"])
                if cat not in raw_algo_by_cat:
                    continue
                seen_dist_p.add(pl)
                seen_dist_prog.add(pk)
                if row.get("helpers") or row.get("imports"):
                    raw_dist_comp_by_cat[cat].append(row)
                    distilled_comp_added += 1
                else:
                    raw_algo_by_cat[cat].append(row)
                    distilled_algo_added += 1
                distilled_added += 1
        print(
            f"Merged {distilled_added} leak-free rows from {args.distilled_corpus} "
            f"(standalone_algo={distilled_algo_added}, comp_dag={distilled_comp_added})"
        )

    algo_rng = random.Random(8088)
    train_algo: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    algo_val_rows: list[dict[str, Any]] = []
    for c, lst in raw_algo_by_cat.items():
        items = list(lst)
        algo_rng.shuffle(items)
        val_n = min(15, max(3, len(items) // 18))
        algo_val_rows.extend(items[:val_n])
        train_algo[c] = items[val_n:]

    comp_val_rows: list[dict[str, Any]] = []
    for c, lst in raw_dist_comp_by_cat.items():
        if not lst:
            continue
        items = list(lst)
        algo_rng.shuffle(items)
        val_n = min(15, max(3, len(items) // 20)) if len(items) > 6 else 1
        comp_val_rows.extend(items[:val_n])
        train_comp[c].extend(items[val_n:])

    val_rows.extend(algo_val_rows)
    val_rows.extend(comp_val_rows)
    long_val_rows = [r for r in algo_val_rows + comp_val_rows if len(r["ids"]) > 48]

    all_algo_flat = [r for lst in raw_algo_by_cat.values() for r in lst]
    algo_cat_counts = {c: len(lst) for c, lst in raw_algo_by_cat.items()}
    algo_long_count = sum(1 for r in all_algo_flat if len(r["ids"]) > 48)
    algo_max_tok = max((len(r["ids"]) for r in all_algo_flat), default=0)

    ood_rl_rows: list[dict[str, Any]] = []
    if args.rl_ood_corpus is not None and args.rl_ood_corpus.is_file():
        seen_ood_p: set[str] = set()
        with args.rl_ood_corpus.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                pl = str(row.get("prompt", "")).strip().lower()
                tt = tuple(row.get("tok_names") or [])
                dg = str(row.get("digest", ""))
                if not tt or len(tt) > FLAGSHIP_MAX_SEQ_LEN:
                    continue
                if (
                    pl in all_forbidden_prompts
                    or tt in all_forbidden_tokens
                    or (dg and dg in algo_forbidden_digests)
                ):
                    filtered_algo_leaks += 1
                    continue
                if pl in seen_ood_p:
                    continue
                seen_ood_p.add(pl)
                ood_rl_rows.append(row)
        print(f"Loaded {len(ood_rl_rows)} leak-free OOD RL twin specs from {args.rl_ood_corpus}")

    if args.anchor_max_rows > 0:
        _stratified_cap_anchors(
            [(train_algo, 0.50), (train_comp, 0.25), (train_corpus, 0.25)],
            args.anchor_max_rows,
        )
        print(
            f"Capped stratified anchor rows (--anchor-max-rows={args.anchor_max_rows}): "
            f"algo={sum(len(v) for v in train_algo.values())}, "
            f"comp={sum(len(v) for v in train_comp.values())}, "
            f"corpus={sum(len(v) for v in train_corpus.values())}"
        )

    all_prompts = sorted(
        {str(x["prompt"]) for lst in train_corpus.values() for x in lst}
        | {str(x["prompt"]) for lst in train_comp.values() for x in lst}
        | {str(x["prompt"]) for lst in train_algo.values() for x in lst}
        | {str(x["prompt"]) for x in ood_rl_rows}
        | {str(x["prompt"]) for x in val_rows}
        | {str(t["prompt"]) for t in plb_suite["zero_shot_tasks"]}
        | {str(t["prompt"]) for t in plb_suite["disambiguation_tasks"]}
        | {str(t["prompt"]) for t in order_tasks}
        | {p for _, p in slice_pairs}
        | {p for _, p in comp_pairs}
        | {str(t["prompt"]) for t in algo_tasks}
    )
    print(
        f"Dataset ready: unique_prompts={len(all_prompts)}, ood_rl={len(ood_rl_rows)}, "
        f"filtered_algo_leaks={filtered_algo_leaks}, certified_algo={len(all_algo_flat)} "
        f"({algo_cat_counts}, long>48={algo_long_count}, val_algo={len(algo_val_rows)}, "
        f"long_val={len(long_val_rows)}, max_tok={algo_max_tok})"
    )

    py_baseline: dict[str, Any] = {}
    need_full_weights = True
    if args.python_baseline_json is not None and args.python_baseline_json.is_file():
        py_baseline = json.loads(args.python_baseline_json.read_text(encoding="utf-8"))
        need_full_weights = False
        print(f"Loaded Raw 7B Python baseline from {args.python_baseline_json}")
    elif args.skip_python_baseline:
        need_full_weights = False
        print("Skipping Raw 7B Python baseline (--skip-python-baseline).")

    print(f"\nLoading 4-bit extractor from {args.model_dir} ({args.model_name})...")
    ext = Qwen25CoderExtractor(
        args.model_dir,
        max_layer=None if need_full_weights else FLAGSHIP_LAYER_END,
    )
    if ext.d_model != FLAGSHIP_D_IN:
        raise RuntimeError(f"Expected 7B d_model={FLAGSHIP_D_IN}, got {ext.d_model}")

    if need_full_weights:
        print("\n=== Step 1: Raw 7B Python Text Baseline (Turn-1 & Turn-2, n=4) ===")
        py_plb = _eval_qwen_python_2turn(ext, list(plb_suite["zero_shot_tasks"]), n_public=4)
        print(
            f"Raw 7B Python PLB (40): T1={py_plb['turn1_solved']}/40 "
            f"T2={py_plb['turn2_solved']}/40 ({py_plb['mean_total_code_tokens']} tok, {py_plb['median_ms']}ms)"
        )
        py_algo = _eval_qwen7b_python_algo(ext, algo_tasks, n_public=4)
        print(
            f"Raw 7B Python AlgoBench (100 scalar / 160 total): T1={py_algo['turn1_solved']}/100 "
            f"T2={py_algo['turn2_solved']}/100 ({py_algo['mean_total_code_tokens']} tok, {py_algo['median_ms']}ms)"
        )
        py_baseline = {"plb_40": py_plb, "algo_bench": py_algo}
        print(f"\nDropping upper 7B layers (> {FLAGSHIP_LAYER_END}) before latent extraction...")
        ext.drop_upper_layers(FLAGSHIP_LAYER_END)

    prompt_sig = hashlib.sha256(
        (f"{args.model_name}:{len(all_prompts)}\n" + "\n".join(all_prompts)).encode("utf-8")
    ).hexdigest()[:16]
    seq_cache_st = (
        args.cache_dir
        / f"flagship_7b_{prompt_sig}_l{FLAGSHIP_LAYER_START}_{FLAGSHIP_LAYER_END}_d{FLAGSHIP_D_IN}.safetensors"
    )
    if not seq_cache_st.is_file():
        print(
            f"Extracting H_{FLAGSHIP_LAYER_START}/H_{FLAGSHIP_LAYER_END} sequences for "
            f"{len(all_prompts)} prompts (packed to {seq_cache_st.name})..."
        )
        h10_list, h14_list = extract_mid_sequences(
            ext,
            all_prompts,
            batch_size=24,
            max_seq_len=FLAGSHIP_MAX_ENC_LEN,
            layer_start=FLAGSHIP_LAYER_START,
            layer_end=FLAGSHIP_LAYER_END,
        )
        save_packed_sequence_cache(seq_cache_st, {"hs": h10_list, "he": h14_list})
        del h10_list
        gc.collect()
    else:
        print(f"Loading H_{FLAGSHIP_LAYER_END} sequences from {seq_cache_st.name}...")
        h14_list = load_packed_sequence_cache(seq_cache_st, ("he",))["he"]
    h14_map = dict(zip(all_prompts, h14_list, strict=True))
    del h14_list
    gc.collect()

    s1_ckpt = args.cache_dir / "direct_latent_decoder_7b_s1.safetensors"
    print(
        f"\n=== Stage 1: DirectLatentWasmDecoder 7B (d_in=3584, d={args.d_model}, "
        f"L={args.n_layers}, H={args.n_heads}, ff={args.d_ff}, max_seq_len=128, vocab=105) ==="
    )
    if args.init_decoder is not None:
        print(f"Warm-starting Stage 1 from {args.init_decoder}...")
        dec_s1 = _load_direct_weights_cpu(args.init_decoder)
        mx.eval(dec_s1.parameters())
        _save_direct_checkpoint(
            dec_s1,
            s1_ckpt,
            source_model=args.model_name,
            source_layer=f"layer_{FLAGSHIP_LAYER_END}_warm_init",
        )
        s1_train = {
            "warm_start_from": args.init_decoder.name,
            "val": _eval_validation_teacher_forced(dec_s1, val_rows, h14_map),
            "long_val": _eval_validation_teacher_forced(dec_s1, long_val_rows, h14_map)
            if long_val_rows
            else None,
        }
    elif args.resume_stage12 and s1_ckpt.is_file():
        print(f"Resuming Stage 1 from existing checkpoint {s1_ckpt.name}...")
        dec_s1 = _load_direct_weights_cpu(s1_ckpt)
        mx.eval(dec_s1.parameters())
        s1_train = {
            "resumed": True,
            "val": _eval_validation_teacher_forced(dec_s1, val_rows, h14_map),
            "long_val": _eval_validation_teacher_forced(dec_s1, long_val_rows, h14_map)
            if long_val_rows
            else None,
        }
    else:
        mx.random.seed(8100)
        dec_s1 = DirectLatentWasmDecoderMLX(
            d_in=FLAGSHIP_D_IN,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            vocab_size=FLAGSHIP_VOCAB_SIZE,
            max_seq_len=FLAGSHIP_MAX_SEQ_LEN,
            max_enc_len=FLAGSHIP_MAX_ENC_LEN,
            dropout=0.05,
        )
        mx.eval(dec_s1.parameters())
        s1_train = _train_direct_stage_7b(
            tag="stage1_7b",
            dec=dec_s1,
            lora=None,
            extractor=None,
            train_corpus=train_corpus,
            train_comp=train_comp,
            train_algo=train_algo,
            val_rows=val_rows,
            long_val_rows=long_val_rows,
            seq_map=h14_map,
            epochs=args.epochs_stage1,
            n_per_cat=args.n_per_cat_s1,
            batch_size=args.batch_size_s1,
            lr=args.lr_stage1,
            seed=8101,
        )
        _save_direct_checkpoint(
            dec_s1,
            s1_ckpt,
            source_model=args.model_name,
            source_layer=f"layer_{FLAGSHIP_LAYER_END}_seq",
        )
    s1_eval = _eval_all_5_suites(
        args.binary,
        s1_ckpt,
        h14_map,
        lora=None,
        extractor=None,
        plb_suite=plb_suite,
        order_tasks=order_tasks,
        slice_pairs=slice_pairs,
        comp_pairs=comp_pairs,
        algo_suite=algo_suite,
    )
    _save_stage12_summary("Stage 1 E2E", s1_eval)

    cases_idx = _load_cases_index(args.corpus_dir)
    s15_ckpt = args.cache_dir / "direct_latent_decoder_7b_s15_rl.safetensors"
    s15_train: dict[str, Any] = {"skipped": True}
    s15_eval: dict[str, Any] | None = None
    if not args.skip_rl and args.rl_rounds > 0:
        print(
            f"\n=== Stage 1.5: Wasmtime Twin-Oracle Online RL "
            f"(rounds={args.rl_rounds}, prompts={args.rl_prompts}, G={args.rl_group_size}, "
            f"beta_kl={args.rl_beta_kl}, lr={args.rl_lr}, anchor_w={args.rl_anchor_weight}, "
            f"ood={len(ood_rl_rows)}) ==="
        )
        s15_train = _train_rl_wasmtime_grpo_stage(
            binary=args.binary,
            dec=dec_s1,
            source_model=args.model_name,
            cache_dir=args.cache_dir,
            train_corpus=train_corpus,
            train_comp=train_comp,
            train_algo=train_algo,
            val_rows=val_rows,
            long_val_rows=long_val_rows,
            h14_map=h14_map,
            cases_idx=cases_idx,
            rl_rounds=args.rl_rounds,
            rl_prompts=args.rl_prompts,
            rl_group_size=args.rl_group_size,
            rl_temp=args.rl_temp,
            rl_beta_kl=args.rl_beta_kl,
            rl_lr=args.rl_lr,
            rl_anchor_weight=args.rl_anchor_weight,
            ood_rl_rows=ood_rl_rows if ood_rl_rows else None,
        )
        _save_direct_checkpoint(
            dec_s1,
            s15_ckpt,
            source_model=args.model_name,
            source_layer=f"layer_{FLAGSHIP_LAYER_END}_rl_grpo",
        )
        s15_eval = _eval_all_5_suites(
            args.binary,
            s15_ckpt,
            h14_map,
            lora=None,
            extractor=None,
            plb_suite=plb_suite,
            order_tasks=order_tasks,
            slice_pairs=slice_pairs,
            comp_pairs=comp_pairs,
            algo_suite=algo_suite,
        )
        _save_stage12_summary("Stage 1.5 RL E2E", s15_eval)

    del h14_map, dec_s1
    gc.collect()
    mx.clear_cache()

    print(f"\nLoading H_{FLAGSHIP_LAYER_START} sequences for Stage 3 In-LLM Turn-2...")
    h10_list = load_packed_sequence_cache(seq_cache_st, ("hs",))["hs"]
    h10_map = dict(zip(all_prompts, h10_list, strict=True))
    del h10_list
    gc.collect()

    s2_ckpt = args.cache_dir / "direct_latent_decoder_7b_s2.safetensors"
    s2_lora_ckpt = args.cache_dir / "qwen25_7b_mid_lora_v1.safetensors"
    s2_train: dict[str, Any] = {"skipped": True}
    s2_eval: dict[str, Any] | None = None
    lora_s2: QwenMidLoraBlocks | None = None
    if args.run_stage2:
        base_s2_src = (
            s15_ckpt
            if s15_eval is not None
            and _suite_combined_score(s15_eval) > _suite_combined_score(s1_eval)
            else s1_ckpt
        )
        print("\n=== Stage 2: Co-Trained QwenMidLoraBlocks(layers 10..14) + Decoder ===")
        lora_s2 = QwenMidLoraBlocks(
            ext, layer_start=FLAGSHIP_LAYER_START, layer_end=FLAGSHIP_LAYER_END
        )
        if args.resume_stage12 and s2_ckpt.is_file() and s2_lora_ckpt.is_file():
            print(
                f"Resuming Stage 2 from existing checkpoints {s2_ckpt.name} + {s2_lora_ckpt.name}..."
            )
            dec_s2 = _load_direct_weights_cpu(s2_ckpt)
            lw_s2 = mx.load(str(s2_lora_ckpt))
            lora_s2.load_weights([(k, v.astype(mx.float32)) for k, v in lw_s2.items()])
            mx.eval(dec_s2.parameters(), lora_s2.parameters())
            s2_train = {
                "resumed": True,
                "val": _eval_validation_teacher_forced(
                    dec_s2, val_rows, h10_map, lora=lora_s2, extractor=ext
                ),
                "long_val": _eval_validation_teacher_forced(
                    dec_s2, long_val_rows, h10_map, lora=lora_s2, extractor=ext
                )
                if long_val_rows
                else None,
            }
        else:
            dec_s2 = _load_direct_weights_cpu(base_s2_src)
            mx.eval(dec_s2.parameters(), lora_s2.parameters())
            s2_train = _train_direct_stage_7b(
                tag="stage2_7b_lora",
                dec=dec_s2,
                lora=lora_s2,
                extractor=ext,
                train_corpus=train_corpus,
                train_comp=train_comp,
                train_algo=train_algo,
                val_rows=val_rows,
                long_val_rows=long_val_rows,
                seq_map=h10_map,
                epochs=args.epochs_stage2,
                n_per_cat=args.n_per_cat_s2,
                batch_size=24,
                lr=args.lr_stage2,
                seed=8201,
            )
            _save_direct_checkpoint(
                dec_s2,
                s2_ckpt,
                source_model=args.model_name,
                source_layer=f"layer_{FLAGSHIP_LAYER_END}_lora",
            )
            _save_lora_checkpoint(lora_s2, s2_lora_ckpt, source_model=args.model_name)

        s2_eval = _eval_all_5_suites(
            args.binary,
            s2_ckpt,
            h10_map,
            lora=lora_s2,
            extractor=ext,
            plb_suite=plb_suite,
            order_tasks=order_tasks,
            slice_pairs=slice_pairs,
            comp_pairs=comp_pairs,
            algo_suite=algo_suite,
        )
        _save_stage12_summary("Stage 2 E2E", s2_eval)
        del dec_s2
        gc.collect()
        mx.clear_cache()

    turn1_candidates: list[tuple[str, Path, dict[str, Any]]] = [
        ("stage1_frozen_h14", s1_ckpt, s1_eval),
    ]
    if s15_eval is not None:
        turn1_candidates.append(("stage15_rl_grpo", s15_ckpt, s15_eval))
    if s2_eval is not None:
        turn1_candidates.append(("stage2_lora", s2_ckpt, s2_eval))

    winner_stage, winner_dec_src, winner_eval = max(
        turn1_candidates, key=lambda item: _suite_combined_score(item[2])
    )
    stage2_wins = winner_stage == "stage2_lora"
    print(
        "\nTurn-1 Winner: "
        + f"{winner_stage} ("
        + ", ".join(f"{n}={_suite_combined_score(e)}" for n, _, e in turn1_candidates)
        + ")"
    )

    # Non-regression promotion gate vs prior flagship_7b_v10_results.json (or v9/v8 fallback)
    prev_res_path = ROOT / "benchmarks" / "results" / "flagship_7b_v10_results.json"
    for cand_name in (
        "flagship_7b_v10_results.json",
        "flagship_7b_v9_results.json",
        "flagship_7b_v8_results.json",
    ):
        cand_path = ROOT / "benchmarks" / "results" / cand_name
        if cand_path.is_file():
            prev_res_path = cand_path
            break
    prev_score = (0, 0, 0, 0, 0)
    if prev_res_path.is_file():
        prev_json = json.loads(prev_res_path.read_text(encoding="utf-8"))
        if isinstance(prev_json.get("promoted_turn1"), dict):
            prev_score = _suite_combined_score(prev_json["promoted_turn1"])
    cand_plb_t1 = int(winner_eval["plb_and_order"]["fast"]["zero_shot_solved"])
    cand_score = _suite_combined_score(winner_eval)
    if args.init_decoder is not None:
        turn1_promoted = (
            winner_stage != "stage1_frozen_h14" and cand_plb_t1 >= 30 and cand_score > prev_score
        )
    else:
        turn1_promoted = cand_plb_t1 >= 30 and cand_score >= prev_score

    CACHE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    promoted_dec_path = CACHE_MODELS_DIR / "direct_latent_decoder_7b_v1.safetensors"
    stale_mid_lora_path = CACHE_MODELS_DIR / "qwen25_7b_mid_lora_v1.safetensors"
    promoted_mid_lora_path: Path | None = None
    if turn1_promoted or not promoted_dec_path.is_file():
        shutil.copyfile(winner_dec_src, promoted_dec_path)
        if stage2_wins:
            promoted_mid_lora_path = stale_mid_lora_path
            shutil.copyfile(s2_lora_ckpt, promoted_mid_lora_path)
        elif stale_mid_lora_path.is_file():
            stale_mid_lora_path.unlink()
        print(
            f"Promoted Turn-1 7B winner ({winner_stage}) {cand_score} > {prev_res_path.name} {prev_score} -> {CACHE_MODELS_DIR}"
        )
    else:
        print(
            f"Retained existing Turn-1 checkpoint (winner={winner_stage}, cand={cand_score}, plb={cand_plb_t1}/40, gate {prev_res_path.name}={prev_score})"
        )

    active_dec_for_t2 = winner_dec_src
    if stage2_wins and lora_s2 is not None:
        plb_zs_prompts = [str(t["prompt"]) for t in plb_suite["zero_shot_tasks"]]
        fixture_seq_map = _stage_to_eff_map(h10_map, plb_zs_prompts, lora_s2, ext)
        if turn1_promoted or not promoted_dec_path.is_file():
            _emit_direct_parity_fixture(
                promoted_dec_path,
                ext,
                fixture_seq_map,
                ROOT / "benchmarks" / "fixtures" / "direct_latent_decoder_7b_parity_v1.json",
                lora=None,
                source_model=args.model_name,
                layer_end=FLAGSHIP_LAYER_END,
            )
    else:
        h14_list_tmp = load_packed_sequence_cache(seq_cache_st, ("he",))["he"]
        h14_tmp = dict(zip(all_prompts, h14_list_tmp, strict=True))
        if turn1_promoted or not promoted_dec_path.is_file():
            _emit_direct_parity_fixture(
                promoted_dec_path,
                ext,
                h14_tmp,
                ROOT / "benchmarks" / "fixtures" / "direct_latent_decoder_7b_parity_v1.json",
                lora=None,
                source_model=args.model_name,
                layer_end=FLAGSHIP_LAYER_END,
            )
        del h14_list_tmp, h14_tmp
        gc.collect()

    s3_train: dict[str, Any] = {"skipped": True, "reason": "turn1_not_promoted"}
    t2_plb: dict[str, Any] = {}
    t2_algo: dict[str, Any] = {}
    mined: list[dict[str, Any]] = []
    feedback_promoted = False
    if turn1_promoted or args.init_decoder is None:
        print("\n=== Stage 3: In-LLM 7B Turn-2 Feedback (H_10 + 4 soft tokens -> H_14^(2)) ===")
        enc_typed = _load_typed_spec_encoder(ROOT / "models" / "typed_spec_encoder_v1.safetensors")
        frozen_dec = _load_direct_weights_cpu(active_dec_for_t2)
        mx.eval(frozen_dec.parameters())

        mine_pool = (
            [r for lst in train_algo.values() for r in lst]
            + [r for lst in train_comp.values() for r in lst]
            + [r for lst in train_corpus.values() for r in lst]
        )
        mine_prompts = sorted(
            {str(r["prompt"]) for r in mine_pool}
            | {str(t["prompt"]) for t in plb_suite["zero_shot_tasks"]}
            | {str(t["prompt"]) for t in algo_tasks}
        )
        if stage2_wins and lora_s2 is not None:
            h14_for_t1 = _stage_to_eff_map(h10_map, mine_prompts, lora_s2, ext)
        else:
            h14_all = load_packed_sequence_cache(seq_cache_st, ("he",))["he"]
            h14_for_t1 = dict(zip(all_prompts, h14_all, strict=True))
            del h14_all
            gc.collect()

        mined = _mine_direct_turn1_rollouts_flagship(
            args.binary,
            active_dec_for_t2,
            enc_typed,
            mine_pool,
            cases_idx,
            h14_for_t1,
            max_rows=2400,
        )
        print(f"Mined {len(mined)} Turn-1 rollouts for Stage 3 In-LLM Turn-2 training.")

        mx.random.seed(8300)
        fb_proj = LatentFeedbackProjectorMLX(
            z_dim=Z_DIM, d_hid=FEEDBACK_D_HID, d_out=FLAGSHIP_D_IN, num_tokens=FEEDBACK_NUM_TOKENS
        )
        t2_lora = QwenMidLoraBlocks(
            ext, layer_start=FLAGSHIP_LAYER_START, layer_end=FLAGSHIP_LAYER_END
        )
        if stage2_wins and lora_s2 is not None:
            t2_lora.load_weights(
                [(k, mx.array(v)) for k, v in _flatten_params(lora_s2.parameters()).items()]
            )
        mx.eval(fb_proj.parameters(), t2_lora.parameters())

        s3_train = _train_in_llm_feedback_stage_7b(
            frozen_dec=frozen_dec,
            fb_proj=fb_proj,
            lora=t2_lora,
            ext=ext,
            mined_rows=mined,
            h10_map=h10_map,
            epochs=args.epochs_stage3,
            batch_size=24,
            lr=args.lr_stage3,
        )
        cand_fb_ckpt = args.cache_dir / "direct_in_llm_feedback_proj_7b_v1.safetensors"
        cand_fb_lora_ckpt = args.cache_dir / "qwen25_7b_feedback_lora_v1.safetensors"
        _save_feedback_proj_checkpoint(fb_proj, cand_fb_ckpt, source_model=args.model_name)
        _save_lora_checkpoint(t2_lora, cand_fb_lora_ckpt, source_model=args.model_name)

        t2_plb = _eval_turn2_suite(
            name="PromptLatentBench_v1",
            binary=args.binary,
            dec_path=active_dec_for_t2,
            enc=enc_typed,
            fb_proj=fb_proj,
            t2_lora=t2_lora,
            ext=ext,
            tasks=list(plb_suite["zero_shot_tasks"]),
            h10_map=h10_map,
            h14_t1_map=h14_for_t1,
            probe_counts=(2, 4),
        )
        t2_algo = _eval_turn2_suite(
            name="AlgoBench_v1",
            binary=args.binary,
            dec_path=active_dec_for_t2,
            enc=enc_typed,
            fb_proj=fb_proj,
            t2_lora=t2_lora,
            ext=ext,
            tasks=algo_tasks,
            h10_map=h10_map,
            h14_t1_map=h14_for_t1,
            probe_counts=(4,),
        )
        print(
            f"Stage 3 Turn-2 PLB (40): T1={t2_plb['probes_4']['turn1_solved']}/40 "
            f"| T2 pure(+2)={t2_plb['probes_2']['turn2_pure_neural_solved']}/40 "
            f"T2 pure(+4)={t2_plb['probes_4']['turn2_pure_neural_solved']}/40 "
            f"| T2 closed(+4)={t2_plb['probes_4']['turn2_closed_loop_solved']}/40"
        )
        print(
            f"Stage 3 Turn-2 AlgoBench (160, n=4): T1={t2_algo['probes_4']['turn1_solved']}/160 "
            f"| T2 pure={t2_algo['probes_4']['turn2_pure_neural_solved']}/160 "
            f"| T2 closed={t2_algo['probes_4']['turn2_closed_loop_solved']}/160"
        )

        feedback_promoted = turn1_promoted and (
            int(t2_plb["probes_4"]["turn2_pure_neural_solved"])
            > int(t2_plb["probes_4"]["turn1_solved"])
            or int(t2_plb["probes_2"]["turn2_pure_neural_solved"])
            > int(t2_plb["probes_2"]["turn1_solved"])
            or int(t2_algo["probes_4"]["turn2_pure_neural_solved"])
            > int(t2_algo["probes_4"]["turn1_solved"])
        )
        if feedback_promoted:
            fb_dest = CACHE_MODELS_DIR / "direct_in_llm_feedback_proj_7b_v1.safetensors"
            fb_lora_dest = CACHE_MODELS_DIR / "qwen25_7b_feedback_lora_v1.safetensors"
            shutil.copyfile(cand_fb_ckpt, fb_dest)
            shutil.copyfile(cand_fb_lora_ckpt, fb_lora_dest)
            _emit_feedback_parity_fixture(
                fb_dest,
                ROOT / "benchmarks" / "fixtures" / "direct_in_llm_feedback_7b_parity_v1.json",
                d_out=FLAGSHIP_D_IN,
                source_model=args.model_name,
            )
    else:
        print(
            "\nSkipping Stage 3 Turn-2 retraining (Turn-1 warm-start RL did not strictly beat promoted v10)."
        )

    stage1_vs_stage15_delta: dict[str, Any] = {}
    if s15_eval is not None:
        stage1_vs_stage15_delta = {
            "plb_fast_delta": int(s15_eval["plb_and_order"]["fast"]["zero_shot_solved"])
            - int(s1_eval["plb_and_order"]["fast"]["zero_shot_solved"]),
            "plb_thorough_delta": int(s15_eval["plb_and_order"]["thorough"]["zero_shot_solved"])
            - int(s1_eval["plb_and_order"]["thorough"]["zero_shot_solved"]),
            "order_fast_delta": int(s15_eval["plb_and_order"]["fast"]["order_sensitivity_solved"])
            - int(s1_eval["plb_and_order"]["fast"]["order_sensitivity_solved"]),
            "order_thorough_delta": int(
                s15_eval["plb_and_order"]["thorough"]["order_sensitivity_solved"]
            )
            - int(s1_eval["plb_and_order"]["thorough"]["order_sensitivity_solved"]),
            "slice_fast_delta": int(s15_eval["slice_comp_fast"]["slice_solved"])
            - int(s1_eval["slice_comp_fast"]["slice_solved"]),
            "slice_thorough_delta": int(s15_eval["slice_comp_thorough"]["slice_solved"])
            - int(s1_eval["slice_comp_thorough"]["slice_solved"]),
            "comp_fast_delta": int(s15_eval["slice_comp_fast"]["comp_solved"])
            - int(s1_eval["slice_comp_fast"]["comp_solved"]),
            "comp_thorough_delta": int(s15_eval["slice_comp_thorough"]["comp_solved"])
            - int(s1_eval["slice_comp_thorough"]["comp_solved"]),
            "algo_fast_delta": int(s15_eval["algo_fast"]["solved"])
            - int(s1_eval["algo_fast"]["solved"]),
            "algo_thorough_delta": int(s15_eval["algo_thorough"]["solved"])
            - int(s1_eval["algo_thorough"]["solved"]),
            "long_gt_48_thorough_delta": int(s15_eval["algo_thorough"]["long_gt_48"]["solved"])
            - int(s1_eval["algo_thorough"]["long_gt_48"]["solved"]),
        }

    payload = {
        "schema_version": 1,
        "arch": "flagship_7b_v11",
        "source_model": args.model_name,
        "layer_start": FLAGSHIP_LAYER_START,
        "layer_end": FLAGSHIP_LAYER_END,
        "d_in": FLAGSHIP_D_IN,
        "decoder_arch": {
            "d_model": args.d_model,
            "n_layers": args.n_layers,
            "n_heads": args.n_heads,
            "d_ff": args.d_ff,
        },
        "max_seq_len": FLAGSHIP_MAX_SEQ_LEN,
        "vocab_size": FLAGSHIP_VOCAB_SIZE,
        "winner_turn1_stage": winner_stage,
        "turn1_promoted": turn1_promoted,
        "mid_lora_promoted": promoted_mid_lora_path is not None,
        "feedback_promoted": feedback_promoted,
        "dataset": {
            "unique_prompts": len(all_prompts),
            "ood_rl_rows": len(ood_rl_rows),
            "filtered_algo_leaks": filtered_algo_leaks,
            "distilled_added": distilled_added,
            "distilled_algo_added": distilled_algo_added,
            "distilled_comp_added": distilled_comp_added,
            "certified_algo_rows": len(all_algo_flat),
            "certified_algo_by_cat": algo_cat_counts,
            "certified_algo_long_gt_48": algo_long_count,
            "certified_algo_max_tok": algo_max_tok,
            "val_rows": len(val_rows),
            "long_val_rows": len(long_val_rows),
            "mined_turn1_rows": len(mined),
        },
        "raw_7b_python_baseline": py_baseline,
        "stage1_frozen_h14": {"train": s1_train, "eval": s1_eval},
        "stage15_rl_grpo": {"train": s15_train, "eval": s15_eval},
        "stage1_vs_stage15_delta": stage1_vs_stage15_delta,
        "stage2_mid_lora": {"train": s2_train, "eval": s2_eval},
        "promoted_turn1": winner_eval,
        "stage3_in_llm_turn2": {
            **s3_train,
            "plb_40": t2_plb,
            "algo_160": t2_algo,
        },
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    res_path = args.out_results
    write_clean_json(res_path, payload)
    print(f"\nSaved flagship 7B results -> {res_path} ({time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
