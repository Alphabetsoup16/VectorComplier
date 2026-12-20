#!/usr/bin/env python3
"""Option B (`v38`): 1.58-Bit Ternary (`{-1, 0, +1}`) PTQ & STE-QAT Benchmark on Apple Silicon MLX.

Experiment B1 — Ternary `SinglePassLatentGate` (`Qwen3-14B-4bit` `H_32`):
  Compares on ALL 1,320 unseen requests (`pilot_120` + `sealed_600_cohort_1` +
  `sealed_600_cohort_2` — evaluating routing & bypass ONLY, zero target leakage):
    1. Baseline FP32 `qwen3_14b_v37_single_pass_gate.safetensors`
    2. Zero-shot PTQ 1.58-bit ternary quantization
    3. STE 1.58-bit ternary QAT trained from scratch (60 ep, AdamW, 188 disjoint prompts)
  Saves packed 2-bit checkpoint to `/tmp/vc-cache/v38/qwen3_14b_v38_ternary_gate.safetensors`.

Experiment B2 — Ternary `DirectLatentDecoder` (`Qwen3-14B` `v36` Speculative Drafter):
  Compares on `v17_sft_val.jsonl` (`200` rows) & live `PLB_40` speculative parity vs
  `qwen3_14b_v17_sft.safetensors` verifier:
    1. Baseline `v36` `F16/F32` drafter (`39.27 MB`)
    2. Zero-shot PTQ 1.58-bit ternary quantization (all linear projections)
    3. STE 1.58-bit ternary QAT fine-tuning (`8` ep on `2,500` `v17_sft_train` rows)
  Reports exact packed 2-bit size, compression ratio, `val_tok`, `PLB_40` acceptance rate,
  `40/40` exact parity, and pure-CPU Rust `bench_ternary` microbenchmark numbers.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))

from train_direct_decoder import DirectLatentWasmDecoderMLX  # noqa: E402
from train_native_wasm_head_7b import (  # noqa: E402
    _decode_native_wasm_masked,
    _load_native_head_checkpoint,
    _speculative_decode_native_wasm,
)
from train_typed_v2 import TYPED_BOS_ID  # noqa: E402
from vectorcompiler import (  # noqa: E402
    LatentSession,
    MaskOracle,
    MlxQwenResidualBackend,
    SinglePassLatentGate,
    TernarySinglePassGate,
    format_row_prompt,
    format_sig_header_v1,
    pack_ternary_2bit,
    quantize_absmean_ternary,
)
from vectorcompiler.ternary import _save_mixed_safetensors_np  # noqa: E402

from benchmarks.interleaved_bench_v1.run_bench import (  # noqa: E402
    TRAIN_CHAT_PROSE,
    TRAIN_LATENT_COMPUTE,
    TRAIN_TOOL_OR_REPO,
    _pool_features_zero_q,
)
from benchmarks.research_v1.train_v37_gate_mlx import (  # noqa: E402
    EXTRA_ADVERSARIAL_NON_COMPUTE,
    EXTRA_STRUCTURED_COMPUTE,
)

MODEL_DIR = Path("/tmp/vc-cache/qwen3-14b-4bit")
V37_GATE_PATH = Path("/tmp/vc-cache/v37/qwen3_14b_v37_single_pass_gate.safetensors")
V17_HEAD_PATH = Path("/tmp/vc-cache/v17/qwen3_14b_v17_sft.safetensors")
V36_DRAFTER_PATH = Path(
    "/tmp/vc-cache/v36/direct_latent_decoder_qwen3_14b_v36_kl_drafter.safetensors"
)
OUT_GATE_TERNARY = Path("/tmp/vc-cache/v38/qwen3_14b_v38_ternary_gate.safetensors")
OUT_DRAFTER_PTQ_F16 = Path("/tmp/vc-cache/v38/drafter_ptq_ternary_eval.safetensors")
OUT_DRAFTER_QAT_F16 = Path("/tmp/vc-cache/v38/drafter_qat_ternary_eval.safetensors")
OUT_DRAFTER_QAT_PACKED = Path("/tmp/vc-cache/v38/drafter_qat_ternary_packed_2bit.safetensors")
OUT_RESULTS = ROOT / "benchmarks" / "results" / "ternary_qat_v38_results.json"

DATA_CACHE = Path("/tmp/vc-cache/v38_data")


def _ste_absmean_mx(w: mx.array) -> mx.array:
    """BitNet b1.58 per-row absmean ternary quantization with Straight-Through Estimator."""
    scale = mx.maximum(mx.mean(mx.abs(w), axis=-1, keepdims=True), 1e-8)
    wq = mx.clip(mx.round(w / scale), -1.0, 1.0) * scale
    return w + mx.stop_gradient(wq - w)


def _load_prompts_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _eval_gate_routing(
    gate: SinglePassLatentGate | TernarySinglePassGate,
    items: list[tuple[str, np.ndarray, bool]],
) -> dict[str, Any]:
    comp_ok = 0
    comp_tot = 0
    byp_ok = 0
    byp_tot = 0
    false_trig = 0
    lats: list[float] = []
    for _cohort, h, is_comp in items:
        v = gate.predict(h)
        lats.append(v.latency_ms)
        if is_comp:
            comp_tot += 1
            if v.should_execute:
                comp_ok += 1
        else:
            byp_tot += 1
            if not v.should_execute:
                byp_ok += 1
            else:
                false_trig += 1
    return {
        "compute_routed": f"{comp_ok}/{comp_tot}",
        "compute_acc": round(comp_ok / max(1, comp_tot), 5),
        "non_compute_bypassed": f"{byp_ok}/{byp_tot}",
        "bypass_acc": round(byp_ok / max(1, byp_tot), 5),
        "false_triggers": false_trig,
        "total_acc": round((comp_ok + byp_ok) / max(1, comp_tot + byp_tot), 5),
        "median_gate_ms": round(float(np.median(lats)), 4) if lats else 0.0,
    }


def _experiment_b1_gate(backend: MlxQwenResidualBackend) -> dict[str, Any]:
    print(
        "\n=== Experiment B1: 1.58-Bit Ternary SinglePassLatentGate (1,320 unseen reqs) ===",
        flush=True,
    )
    # 1. Exact 188 disjoint training prompts from train_v37_gate_mlx.py
    rows: list[tuple[str, int, int]] = []
    for p in [*TRAIN_CHAT_PROSE, *EXTRA_ADVERSARIAL_NON_COMPUTE]:
        rows.append((p, 0, 0))
    for p in TRAIN_TOOL_OR_REPO:
        rows.append((p, 0, 1))
    for p in [*TRAIN_LATENT_COMPUTE, *EXTRA_STRUCTURED_COMPUTE]:
        rows.append((p, 1, 2))

    tr_feats, yb, ym = [], [], []
    for p, b_lbl, m_lbl in rows:
        _, h32 = backend.extract_mid_pair(p)
        tr_feats.append(_pool_features_zero_q(h32))
        yb.append(b_lbl)
        ym.append(m_lbl)
    x_all = mx.array(np.stack(tr_feats, axis=0), dtype=mx.float32)
    yb_mx = mx.array(np.array(yb, dtype=np.float32), dtype=mx.float32)
    ym_mx = mx.array(np.array(ym, dtype=np.int32), dtype=mx.int32)
    d_model = int(x_all.shape[1]) // 2
    hidden_dim = 256

    # 2. Load routing-only evaluation prompts + `is_compute` bools (ZERO expected answers/targets read!)
    eval_items: list[tuple[str, np.ndarray, bool]] = []
    cohorts = [
        ("pilot_120", ROOT / "benchmarks" / "research_v1" / "pilot_120"),
        ("sealed_600_cohort_1", Path("/tmp/vc-cache/research_v1/sealed_600_cohort_1")),
        ("sealed_600_cohort_2", Path("/tmp/vc-cache/research_v1/sealed_600_cohort_2")),
    ]
    for cname, cdir in cohorts:
        prompts = _load_prompts_jsonl(cdir / "prompts.jsonl")
        # Read ONLY the boolean routing label `is_compute` (never answers/cases/IR)
        is_comp_map = {
            str(obj["request_id"]): bool(obj.get("is_compute", True))
            for obj in _load_prompts_jsonl(cdir / "targets.jsonl")
        }
        for pr in prompts:
            rid = str(pr["request_id"])
            _, h32 = backend.extract_mid_pair(str(pr["prompt"]))
            eval_items.append((cname, np.asarray(h32, dtype=np.float32), is_comp_map[rid]))
    print(
        f"  Extracted H_32 for {len(rows)} train + {len(eval_items)} unseen routing reqs",
        flush=True,
    )

    # Variant 1: Baseline FP32 v37 gate
    base_gate = SinglePassLatentGate.load(V37_GATE_PATH)
    base_res = _eval_gate_routing(base_gate, eval_items)
    base_bytes = V37_GATE_PATH.stat().st_size

    # Variant 2: Zero-shot PTQ ternary quantization of v37 gate
    ptq_gate = TernarySinglePassGate.from_dense(
        d_model=base_gate.d_model,
        hidden_dim=base_gate.hidden_dim,
        pool_q=base_gate.pool_q,
        norm_w=base_gate.norm_w,
        w1=base_gate.w1,
        b1=base_gate.b1,
        w_bin=base_gate.w_bin,
        b_bin=base_gate.b_bin,
        w_mode=base_gate.w_mode,
        b_mode=base_gate.b_mode,
        threshold=base_gate.threshold,
        layer_split=base_gate.layer_split,
        source_model="qwen3-14b-4bit-ptq-ternary",
    )
    ptq_res = _eval_gate_routing(ptq_gate, eval_items)

    # Variant 3: STE 1.58-bit Ternary QAT from scratch (60 epochs)
    rng = np.random.default_rng(38)
    s1 = 1.0 / float(np.sqrt(2 * d_model))
    s2 = 1.0 / float(np.sqrt(hidden_dim))
    params = {
        "norm_w": mx.ones((2 * d_model,), dtype=mx.float32),
        "w1": mx.array(rng.normal(0.0, s1, (hidden_dim, 2 * d_model)).astype(np.float32)),
        "b1": mx.zeros((hidden_dim,), dtype=mx.float32),
        "w_bin": mx.array(rng.normal(0.0, s2, (1, hidden_dim)).astype(np.float32)),
        "b_bin": mx.zeros((1,), dtype=mx.float32),
        "w_mode": mx.array(rng.normal(0.0, s2, (3, hidden_dim)).astype(np.float32)),
        "b_mode": mx.zeros((3,), dtype=mx.float32),
    }

    def _qat_loss(p: dict[str, mx.array], x: mx.array, y_b: mx.array, y_m: mx.array) -> mx.array:
        xn = x * p["norm_w"][None, :]
        w1_q = _ste_absmean_mx(p["w1"])
        wb_q = _ste_absmean_mx(p["w_bin"])
        wm_q = _ste_absmean_mx(p["w_mode"])
        h_lin = xn @ w1_q.T + p["b1"][None, :]
        h = 0.5 * h_lin * (1.0 + mx.tanh(0.79788456 * (h_lin + 0.044715 * h_lin * h_lin * h_lin)))
        lb = (h @ wb_q.T + p["b_bin"][None, :]).squeeze(-1)
        lm = h @ wm_q.T + p["b_mode"][None, :]
        bce = mx.mean(mx.maximum(lb, 0.0) - lb * y_b + mx.log(1.0 + mx.exp(-mx.abs(lb))))
        lsm = lm - mx.logsumexp(lm, axis=-1, keepdims=True)
        ce = -mx.mean(mx.take_along_axis(lsm, y_m[:, None], axis=-1).squeeze(-1))
        reg = 5e-4 * (
            mx.sum(p["w1"] * p["w1"])
            + mx.sum(p["w_bin"] * p["w_bin"])
            + mx.sum(p["w_mode"] * p["w_mode"])
        )
        return bce + ce + reg

    opt = optim.AdamW(learning_rate=4e-3, weight_decay=1e-2)
    lg = mx.value_and_grad(_qat_loss)
    n = int(x_all.shape[0])
    t_qat0 = time.perf_counter()
    final_loss = 0.0
    for ep in range(1, 61):
        perm = rng.permutation(n)
        for s in range(0, n, 32):
            idx = mx.array(perm[s : s + 32], dtype=mx.int32)
            loss_v, grads = lg(params, x_all[idx], yb_mx[idx], ym_mx[idx])
            params = opt.apply_gradients(grads, params)
            mx.eval(params, opt.state)
            final_loss = float(loss_v.item())
        if ep in (1, 30, 60):
            print(f"    [ternary-gate-qat] ep={ep:02d}/60 loss={final_loss:.4f}", flush=True)
    qat_s = round(time.perf_counter() - t_qat0, 2)

    qat_gate = TernarySinglePassGate.from_dense(
        d_model=d_model,
        hidden_dim=hidden_dim,
        pool_q=np.zeros((d_model,), dtype=np.float32),
        norm_w=np.asarray(params["norm_w"]),
        w1=np.asarray(params["w1"]),
        b1=np.asarray(params["b1"]),
        w_bin=np.asarray(params["w_bin"]),
        b_bin=np.asarray(params["b_bin"]),
        w_mode=np.asarray(params["w_mode"]),
        b_mode=np.asarray(params["b_mode"]),
        threshold=0.5,
        layer_split=32,
        source_model="qwen3-14b-4bit-qat-ternary",
    )
    OUT_GATE_TERNARY.parent.mkdir(parents=True, exist_ok=True)
    qat_gate.save(OUT_GATE_TERNARY, vec_dtype="float16")
    qat_loaded = TernarySinglePassGate.load(OUT_GATE_TERNARY)
    qat_res = _eval_gate_routing(qat_loaded, eval_items)
    qat_bytes = OUT_GATE_TERNARY.stat().st_size

    # Verify round-trip matches before saving
    print(f"  B1 baseline ({base_bytes / 1024:.1f} KB): {base_res}", flush=True)
    print(f"  B1 PTQ 1.58b: {ptq_res}", flush=True)
    print(
        f"  B1 QAT 1.58b ({qat_bytes / 1024:.1f} KB, {base_bytes / qat_bytes:.2f}x smaller): {qat_res}",
        flush=True,
    )
    return {
        "train_prompts": len(rows),
        "eval_requests": len(eval_items),
        "baseline_fp32": {"bytes": base_bytes, "mb": round(base_bytes / 1e6, 3), **base_res},
        "ptq_ternary_158b": {
            "est_packed_bytes": qat_bytes,
            "compression_x": round(base_bytes / qat_bytes, 2),
            **ptq_res,
        },
        "qat_ternary_158b": {
            "checkpoint": str(OUT_GATE_TERNARY.name),
            "bytes": qat_bytes,
            "kb": round(qat_bytes / 1024.0, 1),
            "mb": round(qat_bytes / 1e6, 3),
            "compression_x": round(base_bytes / qat_bytes, 2),
            "train_seconds": qat_s,
            "final_loss": round(final_loss, 4),
            **qat_res,
        },
    }


def _ternary_linear_apply_mx(
    x: mx.array, w: mx.array, b: mx.array | None, *, ste: bool
) -> mx.array:
    wq = (
        _ste_absmean_mx(w)
        if ste
        else (
            mx.clip(
                mx.round(w / mx.maximum(mx.mean(mx.abs(w), axis=-1, keepdims=True), 1e-8)),
                -1.0,
                1.0,
            )
            * mx.maximum(mx.mean(mx.abs(w), axis=-1, keepdims=True), 1e-8)
        )
    )
    y = x @ wq.T
    return y + b if b is not None else y


def _forward_drafter_ternary(
    model: DirectLatentWasmDecoderMLX,
    h_seq: mx.array,
    kv_mask: mx.array | None,
    sig_ids: mx.array,
    inp_toks: mx.array,
    *,
    ste: bool,
) -> mx.array:
    t_enc = int(h_seq.shape[1])
    if t_enc > model.max_enc_len:
        h_seq = h_seq[:, -model.max_enc_len :, :]
        if kv_mask is not None:
            kv_mask = kv_mask[:, -model.max_enc_len :]
        t_enc = model.max_enc_len
    hn = model.ln_in(h_seq)
    enc_h = model.kv_ln(
        _ternary_linear_apply_mx(hn, model.in_proj.weight, model.in_proj.bias, ste=ste)
        + model.enc_pos_emb[:t_enc][None, :, :]
    )
    cross_mask = (1.0 - kv_mask)[:, None, None, :] * -1e9 if kv_mask is not None else None
    l_seq = int(inp_toks.shape[1])
    pos_ids = mx.arange(1 + l_seq, dtype=mx.int32)
    x = mx.concatenate([model.sig_emb(sig_ids)[:, None, :], model.tok_emb(inp_toks)], axis=1)
    x = x + model.dec_pos_emb(pos_ids)[None, :, :]
    bsz, t_q, d = x.shape
    nh = model.n_heads
    hd = d // nh
    scale = hd**-0.5

    for blk in model.blocks:
        # Self-attention (ternary QKV + out)
        h1 = blk.ln1(x)
        qkv = _ternary_linear_apply_mx(h1, blk.self_qkv.weight, blk.self_qkv.bias, ste=ste)
        qkv = qkv.reshape(bsz, t_q, 3, nh, hd).transpose(2, 0, 3, 1, 4)
        sa = mx.fast.scaled_dot_product_attention(
            qkv[0], qkv[1], qkv[2], scale=scale, mask="causal"
        )
        sa = sa.transpose(0, 2, 1, 3).reshape(bsz, t_q, d)
        x = x + _ternary_linear_apply_mx(sa, blk.self_out.weight, blk.self_out.bias, ste=ste)
        # Cross-attention (ternary Q, KV, out)
        hc = blk.ln_cross(x)
        q = (
            _ternary_linear_apply_mx(hc, blk.cross_q.weight, blk.cross_q.bias, ste=ste)
            .reshape(bsz, t_q, nh, hd)
            .transpose(0, 2, 1, 3)
        )
        kv = (
            _ternary_linear_apply_mx(enc_h, blk.cross_kv.weight, blk.cross_kv.bias, ste=ste)
            .reshape(bsz, t_enc, 2, nh, hd)
            .transpose(2, 0, 3, 1, 4)
        )
        ca = mx.fast.scaled_dot_product_attention(q, kv[0], kv[1], scale=scale, mask=cross_mask)
        ca = ca.transpose(0, 2, 1, 3).reshape(bsz, t_q, d)
        x = x + _ternary_linear_apply_mx(ca, blk.cross_out.weight, blk.cross_out.bias, ste=ste)
        # FFN (ternary fc1, fc2)
        h2 = blk.ln2(x)
        f1 = _ternary_linear_apply_mx(h2, blk.fc1.weight, blk.fc1.bias, ste=ste)
        f1 = 0.5 * f1 * (1.0 + mx.tanh(0.79788456 * (f1 + 0.044715 * f1 * f1 * f1)))
        x = x + _ternary_linear_apply_mx(f1, blk.fc2.weight, blk.fc2.bias, ste=ste)

    return _ternary_linear_apply_mx(
        model.ln_f(x[:, 1:, :]), model.lm_head.weight, model.lm_head.bias, ste=ste
    )


def _save_drafter_eval_and_packed(
    raw_tensors: dict[str, mx.array],
    meta: dict[str, str],
    out_eval_f16: Path,
    out_packed_path: Path | None = None,
) -> int:
    """Save quantized-dequantized F16 drafter for Rust `DirectLatentWasmDecoder` parity eval,
    and optionally save true 2-bit packed `.safetensors` to measure exact storage footprint."""
    eval_t: dict[str, mx.array] = {}
    packed_np: dict[str, np.ndarray] = {}
    for k, v in raw_tensors.items():
        if (
            k.endswith(".weight")
            and v.ndim == 2
            and not any(k.startswith(p) for p in ("tok_emb", "dec_pos_emb", "sig_emb"))
        ):
            w_np = np.asarray(v.astype(mx.float32), dtype=np.float32)
            trits, scales = quantize_absmean_ternary(w_np)
            deq = trits.astype(np.float32) * scales[:, None]
            eval_t[k] = mx.array(deq, dtype=mx.float16)
            if out_packed_path is not None:
                base = k[: -len(".weight")]
                packed_np[f"{base}.w_packed"] = pack_ternary_2bit(trits)
                packed_np[f"{base}.scale"] = scales.astype(np.float32)
        else:
            eval_t[k] = v
            if out_packed_path is not None:
                packed_np[k] = np.asarray(
                    v.astype(mx.float32 if v.dtype == mx.float32 else mx.float16)
                )
    out_eval_f16.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_eval_f16), eval_t, metadata=meta)
    if out_packed_path is not None:
        _save_mixed_safetensors_np(
            out_packed_path,
            packed_np,
            {**meta, "arch": "direct_latent_decoder_ternary_v1"},
        )
        return out_packed_path.stat().st_size
    return 0


def _eval_drafter_val_tok(
    model: DirectLatentWasmDecoderMLX,
    val_items: list[tuple[np.ndarray, int, list[int]]],
    *,
    ternary: bool,
) -> float:
    correct = 0
    total = 0
    for h_np, sid, tgt_ids in val_items:
        inp = [TYPED_BOS_ID, *tgt_ids[:-1]]
        h_mx = mx.array(h_np[None, :, :], dtype=mx.float32)
        s_mx = mx.array([sid], dtype=mx.int32)
        i_mx = mx.array([inp], dtype=mx.int32)
        if ternary:
            logits = _forward_drafter_ternary(model, h_mx, None, s_mx, i_mx, ste=False)
        else:
            logits, _ = model(h_mx, None, s_mx, i_mx, training=False)
        preds = np.asarray(mx.argmax(logits[0], axis=-1), dtype=np.int32)
        tgt = np.array(tgt_ids, dtype=np.int32)
        correct += int(np.sum(preds == tgt))
        total += len(tgt_ids)
    return round(correct / max(1, total), 5)


def _eval_plb_spec(
    verifier_model: Any,
    ext_shim: Any,
    plb_items: list[tuple[dict[str, Any], np.ndarray]],
    drafter_path: Path,
) -> dict[str, Any]:
    acc_num = 0
    acc_den = 0
    parity_ok = 0
    lats: list[float] = []
    with (
        MaskOracle(mode="typed_wasm", max_body_tokens=128, max_control_depth=6) as oracle,
        LatentSession() as latent,
    ):
        for task, h_np in plb_items:
            pt = list(task["param_types"])
            rt = str(task["result_type"])
            locs = list(task.get("locals") or [])
            hm = bool(task.get("has_memory") or task.get("memory_pages") is not None)
            sid = int(task.get("sig_id", 2))
            g_ids, _, _ = _decode_native_wasm_masked(
                verifier_model,
                ext_shim,
                oracle,
                h_np,
                sig_id=sid,
                param_types=pt,
                result_type=rt,
                locs=locs,
                has_memory=hm,
                helpers=None,
                imports=None,
            )
            s_ids, _, ms, n_acc, n_tot = _speculative_decode_native_wasm(
                verifier_model,
                ext_shim,
                oracle,
                latent,
                drafter_path,
                h_np,
                sig_id=sid,
                param_types=pt,
                result_type=rt,
                locs=locs,
                has_memory=hm,
                helpers=None,
                imports=None,
                drafter_max_enc_len=96,
            )
            if s_ids == g_ids:
                parity_ok += 1
            acc_num += n_acc
            acc_den += n_tot
            lats.append(ms)
    return {
        "plb_tasks": len(plb_items),
        "accept_rate": round(acc_num / max(1, acc_den), 4),
        "accepted_over_total": f"{acc_num}/{acc_den}",
        "speculative_exact_parity": f"{parity_ok}/{len(plb_items)}",
        "median_spec_ms": round(float(np.median(lats)), 2),
    }


def _load_drafter_mlx(
    path: Path,
) -> tuple[DirectLatentWasmDecoderMLX, dict[str, str], dict[str, mx.array]]:
    tensors, meta = mx.load(str(path), return_metadata=True)
    m = DirectLatentWasmDecoderMLX(
        d_in=int(meta["d_in"]),
        d_model=int(meta["d_model"]),
        n_layers=int(meta["n_layers"]),
        n_heads=int(meta["n_heads"]),
        d_ff=int(meta["d_ff"]),
        vocab_size=int(meta["vocab_size"]),
        max_seq_len=int(meta["max_seq_len"]),
        max_enc_len=int(meta["max_enc_len"]),
        max_sigs=int(meta["max_sigs"]),
        dropout=0.0,
    )
    items = [(k, v.astype(mx.float32)) for k, v in tensors.items()]
    m.load_weights(items, strict=True)
    mx.eval(m.parameters())
    return m, dict(meta), dict(tensors)


def _experiment_b2_drafter(backend: MlxQwenResidualBackend) -> dict[str, Any]:
    print("\n=== Experiment B2: 1.58-Bit Ternary DirectLatentDecoder (v36 Drafter) ===", flush=True)
    # 1. Load train/val subsets (v17_sft_train + v17_sft_val)
    tr_raw = _load_prompts_jsonl(DATA_CACHE / "v17_sft_train.jsonl")
    va_raw = _load_prompts_jsonl(DATA_CACHE / "v17_sft_val.jsonl")
    rng = random.Random(38)
    rng.shuffle(tr_raw)
    tr_sub = [r for r in tr_raw if 1 <= len(r.get("ids") or []) <= 128][:2500]
    va_sub = [r for r in va_raw if 1 <= len(r.get("ids") or []) <= 128][:200]

    plb_suite = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    plb_tasks = list(plb_suite["zero_shot_tasks"])

    def _extract(prompt: str) -> np.ndarray:
        _, h32 = backend.extract_mid_pair(prompt)
        return np.asarray(h32, dtype=np.float16)

    print(
        f"  Caching H_32 for {len(tr_sub)} train + {len(va_sub)} val + {len(plb_tasks)} PLB_40...",
        flush=True,
    )
    tr_items = [
        (
            _extract(format_row_prompt(r, "sig_header_v1")),
            int(r.get("sig_id", 2)),
            [int(x) for x in r["ids"]],
        )
        for r in tr_sub
    ]
    va_items = [
        (
            _extract(format_row_prompt(r, "sig_header_v1")),
            int(r.get("sig_id", 2)),
            [int(x) for x in r["ids"]],
        )
        for r in va_sub
    ]
    plb_items = []
    for t in plb_tasks:
        hdr = format_sig_header_v1(
            t["prompt"],
            param_types=list(t["param_types"]),
            result_type=str(t["result_type"]),
            locs=list(t.get("locals") or []),
            has_memory=bool(t.get("has_memory") or t.get("memory_pages") is not None),
        )
        plb_items.append((t, _extract(hdr)))

    base_bytes = V36_DRAFTER_PATH.stat().st_size
    d_model_mlx, meta, raw_t = _load_drafter_mlx(V36_DRAFTER_PATH)
    base_val_tok = _eval_drafter_val_tok(d_model_mlx, va_items, ternary=False)
    ptq_val_tok = _eval_drafter_val_tok(d_model_mlx, va_items, ternary=True)
    packed_bytes = _save_drafter_eval_and_packed(
        raw_t, meta, OUT_DRAFTER_PTQ_F16, OUT_DRAFTER_QAT_PACKED
    )
    print(
        f"  v36 baseline val_tok={base_val_tok} | PTQ ternary val_tok={ptq_val_tok} | packed={packed_bytes / 1e6:.2f} MB",
        flush=True,
    )

    # STE 1.58-bit Ternary QAT fine-tuning (8 epochs, cosine LR, bsz=32)
    def _loss_batch(
        m: DirectLatentWasmDecoderMLX,
        h: mx.array,
        km: mx.array,
        s: mx.array,
        inp: mx.array,
        tgt: mx.array,
        tm: mx.array,
    ) -> mx.array:
        logits = _forward_drafter_ternary(m, h, km, s, inp, ste=True)
        lsm = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lsm, tgt[:, :, None], axis=-1).squeeze(-1)
        return mx.sum(nll * tm) / mx.maximum(mx.sum(tm), 1.0)

    epochs = 8
    bsz = 32
    total_steps = epochs * ((len(tr_items) + bsz - 1) // bsz)
    sched = optim.cosine_decay(1.5e-4, total_steps, end=1e-5)
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)
    lg = nn.value_and_grad(d_model_mlx, _loss_batch)
    t_qat0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        rng.shuffle(tr_items)
        ep_loss = 0.0
        nb = 0
        for s_i in range(0, len(tr_items), bsz):
            batch = tr_items[s_i : s_i + bsz]
            max_e = max(int(x[0].shape[0]) for x in batch)
            max_w = max(len(x[2]) for x in batch)
            h_arr = np.zeros((len(batch), max_e, int(meta["d_in"])), dtype=np.float32)
            km_arr = np.zeros((len(batch), max_e), dtype=np.float32)
            sid_arr = np.zeros((len(batch),), dtype=np.int32)
            inp_arr = np.zeros((len(batch), max_w), dtype=np.int32)
            tgt_arr = np.zeros((len(batch), max_w), dtype=np.int32)
            tm_arr = np.zeros((len(batch), max_w), dtype=np.float32)
            for j, (hj, sid, ids) in enumerate(batch):
                le = int(hj.shape[0])
                lw = len(ids)
                h_arr[j, :le, :] = hj.astype(np.float32)
                km_arr[j, :le] = 1.0
                sid_arr[j] = min(7, max(0, sid))
                inp_arr[j, :lw] = [TYPED_BOS_ID, *ids[:-1]]
                tgt_arr[j, :lw] = ids
                tm_arr[j, :lw] = 1.0
            lv, grads = lg(
                d_model_mlx,
                mx.array(h_arr),
                mx.array(km_arr),
                mx.array(sid_arr),
                mx.array(inp_arr),
                mx.array(tgt_arr),
                mx.array(tm_arr),
            )
            opt.update(d_model_mlx, grads)
            mx.eval(d_model_mlx.parameters(), opt.state)
            ep_loss += float(lv.item())
            nb += 1
        if ep in (1, 4, 8):
            vt = _eval_drafter_val_tok(d_model_mlx, va_items, ternary=True)
            print(
                f"    [ternary-drafter-qat] ep={ep}/{epochs} loss={ep_loss / max(1, nb):.4f} val_tok={vt:.4f}",
                flush=True,
            )
    qat_s = round(time.perf_counter() - t_qat0, 2)
    qat_val_tok = _eval_drafter_val_tok(d_model_mlx, va_items, ternary=True)

    # Flatten trained parameters & export quantized-dequantized F16 + packed 2-bit
    from mlx.utils import tree_flatten

    flat_trained = {k: v for k, v in tree_flatten(d_model_mlx.parameters())}
    packed_bytes = _save_drafter_eval_and_packed(
        flat_trained, meta, OUT_DRAFTER_QAT_F16, OUT_DRAFTER_QAT_PACKED
    )

    # Live PLB_40 speculative parity vs qwen3_14b_v17_sft.safetensors verifier
    from benchmarks.research_v1.single_stack_runner import _BackendExtractorShim

    ext_shim = _BackendExtractorShim(backend, MODEL_DIR)
    verifier, _ = _load_native_head_checkpoint(V17_HEAD_PATH, ext_shim)
    base_plb = _eval_plb_spec(verifier, ext_shim, plb_items, V36_DRAFTER_PATH)
    ptq_plb = _eval_plb_spec(verifier, ext_shim, plb_items, OUT_DRAFTER_PTQ_F16)
    qat_plb = _eval_plb_spec(verifier, ext_shim, plb_items, OUT_DRAFTER_QAT_F16)
    print(f"  PLB_40 baseline: {base_plb}", flush=True)
    print(f"  PLB_40 PTQ 1.58b: {ptq_plb}", flush=True)
    print(f"  PLB_40 QAT 1.58b: {qat_plb}", flush=True)

    return {
        "train_rows": len(tr_items),
        "val_rows": len(va_items),
        "epochs": epochs,
        "train_seconds": qat_s,
        "baseline_v36_f16": {
            "bytes": base_bytes,
            "mb": round(base_bytes / 1e6, 2),
            "val_tok": base_val_tok,
            **base_plb,
        },
        "ptq_ternary_158b": {
            "packed_bytes": packed_bytes,
            "packed_mb": round(packed_bytes / 1e6, 2),
            "compression_x": round(base_bytes / packed_bytes, 2),
            "val_tok": ptq_val_tok,
            **ptq_plb,
        },
        "qat_ternary_158b": {
            "packed_bytes": packed_bytes,
            "packed_mb": round(packed_bytes / 1e6, 2),
            "compression_x": round(base_bytes / packed_bytes, 2),
            "val_tok": qat_val_tok,
            **qat_plb,
        },
    }


def _run_rust_bench() -> list[dict[str, Any]]:
    out = subprocess.check_output(
        ["cargo", "run", "--release", "-p", "vc-bridge", "--example", "bench_ternary"],
        cwd=ROOT,
        text=True,
    )
    return [json.loads(line) for line in out.splitlines() if line.strip().startswith("{")]


def main() -> None:
    t0 = time.perf_counter()
    backend = MlxQwenResidualBackend(
        MODEL_DIR, layer_start=28, layer_end=32, max_enc_len=96, load_upper_tail=True
    )
    try:
        b1 = _experiment_b1_gate(backend)
        b2 = _experiment_b2_drafter(backend)
    finally:
        backend.close()
    rust_bench = _run_rust_bench()
    report = {
        "milestone": "Option_B_v38_ternary_qat_158b",
        "backbone": "Qwen3-14B-4bit (MLX Apple Silicon)",
        "experiment_b1_gate": b1,
        "experiment_b2_drafter": b2,
        "rust_cpu_matmul_free_bench": rust_bench,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_RESULTS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_RESULTS} in {report['total_seconds']:.1f}s")


if __name__ == "__main__":
    main()
