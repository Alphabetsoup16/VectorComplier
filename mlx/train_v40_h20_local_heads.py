#!/usr/bin/env python3
"""Wave 4 (`v40`) Local Apple Silicon MLX Trainer for `H_20` Auxiliary Heads (`$0`).

Runs on ONE frozen `/tmp/vc-cache/qwen3-14b-4bit` (`MlxQwenResidualBackend`, `layer_start=16, layer_end=20`):
  1. FP32 `SinglePassLatentGate` (`layer_split=20`) & 1.58-bit STE-QAT `TernarySinglePassGate`
     trained on the exact 188 disjoint dev prompts; evaluated for routing/bypass ONLY
     (boolean `is_compute`, ZERO answers/IR read!) on all 1,320 unseen requests (`pilot_120` +
     `sealed_600_cohort_1` + `sealed_600_cohort_2`).
  2. `~1.98 MB` F16 `NeuralInterfaceExtractor` (`vc_interface_extractor_v1`, `d_model=5120`,
     `hidden_dim=96`, `layer_split=20`) trained strictly on `v40_sft_train.jsonl` (+ synthetic
     format wrappers derived ONLY from `v40_sft_train.jsonl`) and evaluated on `v40_sft_val.jsonl`.
  3. 30-payload readout fidelity check at `layer_end=20` comparing
     `qwen3_14b_v33_vocab_result_projector.safetensors` vs `identity_init(5120)`.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import (  # noqa: E402
    BackboneVocabResultProjector,
    MlxQwenResidualBackend,
    NeuralInterfaceExtractor,
    SinglePassLatentGate,
    TernarySinglePassGate,
    canonical_sig_id,
)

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
V33_PROJ = Path("/tmp/vc-cache/v33/qwen3_14b_v33_vocab_result_projector.safetensors")
V40_TRAIN = Path("/tmp/vc-v40-build/v40_sft_train.jsonl")
V40_VAL = Path("/tmp/vc-v40-build/v40_sft_val.jsonl")
OUT_DIR = Path("/tmp/vc-cache/v40")
OUT_GATE_FP32 = OUT_DIR / "qwen3_14b_v40_h20_single_pass_gate.safetensors"
OUT_GATE_TERN = OUT_DIR / "qwen3_14b_v40_h20_ternary_gate.safetensors"
OUT_IFACE = OUT_DIR / "qwen3_14b_v40_h20_interface_extractor.safetensors"
OUT_PROJ = OUT_DIR / "qwen3_14b_v40_h20_vocab_result_projector.safetensors"
OUT_SUMMARY = OUT_DIR / "h20_local_heads_summary.json"


def _ste_absmean_mx(w: mx.array) -> mx.array:
    scale = mx.maximum(mx.mean(mx.abs(w), axis=-1, keepdims=True), 1e-8)
    wq = mx.clip(mx.round(w / scale), -1.0, 1.0) * scale
    return w + mx.stop_gradient(wq - w)


def _gelu_mx(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.tanh(0.79788456 * (x + 0.044715 * x * x * x)))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _eval_gate_routing(
    gate: SinglePassLatentGate | TernarySinglePassGate,
    items: list[tuple[str, np.ndarray, bool]],
) -> dict[str, Any]:
    comp_ok = comp_tot = byp_ok = byp_tot = false_trig = 0
    lats: list[float] = []
    for _cname, h, is_comp in items:
        v = gate.predict(h)
        lats.append(v.latency_ms)
        if is_comp:
            comp_tot += 1
            comp_ok += int(v.should_execute)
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


def _part1_h20_gates(backend: MlxQwenResidualBackend) -> dict[str, Any]:
    print("\n=== Part 1: H_20 SinglePassLatentGate (FP32 + 1.58-bit Ternary QAT) ===", flush=True)
    pilot_set = {
        str(r["prompt"]).strip().lower()
        for r in _load_jsonl(ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl")
    }
    rows: list[tuple[str, int, int]] = []
    for p in [*TRAIN_CHAT_PROSE, *EXTRA_ADVERSARIAL_NON_COMPUTE]:
        assert p.strip().lower() not in pilot_set
        rows.append((p, 0, 0))
    for p in TRAIN_TOOL_OR_REPO:
        assert p.strip().lower() not in pilot_set
        rows.append((p, 0, 1))
    for p in [*TRAIN_LATENT_COMPUTE, *EXTRA_STRUCTURED_COMPUTE]:
        assert p.strip().lower() not in pilot_set
        rows.append((p, 1, 2))

    tr_feats, yb, ym = [], [], []
    for p, b_lbl, m_lbl in rows:
        _, h20 = backend.extract_mid_pair(p)
        tr_feats.append(_pool_features_zero_q(h20))
        yb.append(b_lbl)
        ym.append(m_lbl)
    x_all = mx.array(np.stack(tr_feats, axis=0), dtype=mx.float32)
    yb_mx = mx.array(np.array(yb, dtype=np.float32), dtype=mx.float32)
    ym_mx = mx.array(np.array(ym, dtype=np.int32), dtype=mx.int32)
    d_model = int(x_all.shape[1]) // 2
    hidden_dim = 256

    # Extract routing-only eval H_20 (ZERO targets/answers/IR read — only `is_compute` bool!)
    eval_items: list[tuple[str, np.ndarray, bool]] = []
    for cname, cdir in [
        ("pilot_120", ROOT / "benchmarks" / "research_v1" / "pilot_120"),
        ("sealed_600_cohort_1", Path("/tmp/vc-cache/research_v1/sealed_600_cohort_1")),
        ("sealed_600_cohort_2", Path("/tmp/vc-cache/research_v1/sealed_600_cohort_2")),
    ]:
        prompts = _load_jsonl(cdir / "prompts.jsonl")
        is_comp_map = {
            str(o["request_id"]): bool(o.get("is_compute", True))
            for o in _load_jsonl(cdir / "targets.jsonl")
        }
        for pr in prompts:
            _, h20 = backend.extract_mid_pair(str(pr["prompt"]))
            eval_items.append(
                (cname, np.asarray(h20, dtype=np.float32), is_comp_map[str(pr["request_id"])])
            )
    print(
        f"  Extracted H_20 for {len(rows)} train + {len(eval_items)} routing-only eval reqs",
        flush=True,
    )

    # 1a. FP32 Gate
    def _train_gate(
        *, ternary_ste: bool, seed: int, epochs: int, lr: float, reg_w: float
    ) -> dict[str, mx.array]:
        rng = np.random.default_rng(seed)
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

        def _loss(p: dict[str, mx.array], x: mx.array, y_b: mx.array, y_m: mx.array) -> mx.array:
            xn = x * p["norm_w"][None, :]
            w1 = _ste_absmean_mx(p["w1"]) if ternary_ste else p["w1"]
            wb = _ste_absmean_mx(p["w_bin"]) if ternary_ste else p["w_bin"]
            wm = _ste_absmean_mx(p["w_mode"]) if ternary_ste else p["w_mode"]
            h = _gelu_mx(xn @ w1.T + p["b1"][None, :])
            lb = (h @ wb.T + p["b_bin"][None, :]).squeeze(-1)
            lm = h @ wm.T + p["b_mode"][None, :]
            bce = mx.mean(mx.maximum(lb, 0.0) - lb * y_b + mx.log(1.0 + mx.exp(-mx.abs(lb))))
            lsm = lm - mx.logsumexp(lm, axis=-1, keepdims=True)
            ce = -mx.mean(mx.take_along_axis(lsm, y_m[:, None], axis=-1).squeeze(-1))
            reg = reg_w * (
                mx.sum(p["w1"] ** 2) + mx.sum(p["w_bin"] ** 2) + mx.sum(p["w_mode"] ** 2)
            )
            return bce + ce + reg

        opt = optim.AdamW(learning_rate=lr, weight_decay=1e-2)
        lg = mx.value_and_grad(_loss)
        n = int(x_all.shape[0])
        for _ep in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, 32):
                idx = mx.array(perm[s : s + 32], dtype=mx.int32)
                _lv, grads = lg(params, x_all[idx], yb_mx[idx], ym_mx[idx])
                opt.update(params, grads)
                mx.eval(params, opt.state)
        return params

    p_fp = _train_gate(ternary_ste=False, seed=40, epochs=60, lr=3e-3, reg_w=1e-3)
    gate_fp = SinglePassLatentGate(
        d_model=d_model,
        hidden_dim=hidden_dim,
        pool_q=np.zeros((d_model,), dtype=np.float32),
        norm_w=np.array(p_fp["norm_w"], dtype=np.float32),
        w1=np.array(p_fp["w1"], dtype=np.float32),
        b1=np.array(p_fp["b1"], dtype=np.float32),
        w_bin=np.array(p_fp["w_bin"], dtype=np.float32),
        b_bin=np.array(p_fp["b_bin"], dtype=np.float32),
        w_mode=np.array(p_fp["w_mode"], dtype=np.float32),
        b_mode=np.array(p_fp["b_mode"], dtype=np.float32),
        threshold=0.5,
        layer_split=20,
        source_model="qwen3-14b-4bit-h20",
    )
    gate_fp.save(OUT_GATE_FP32, dtype="float32")
    fp_res = _eval_gate_routing(gate_fp, eval_items)
    print(f"  FP32 H_20 gate ({OUT_GATE_FP32.stat().st_size / 1024:.1f} KB): {fp_res}", flush=True)

    # 1b. STE-QAT 1.58-bit Ternary Gate
    p_t = _train_gate(ternary_ste=True, seed=41, epochs=75, lr=4e-3, reg_w=5e-4)
    gate_t = TernarySinglePassGate.from_dense(
        d_model=d_model,
        hidden_dim=hidden_dim,
        pool_q=np.zeros((d_model,), dtype=np.float32),
        norm_w=np.array(p_t["norm_w"], dtype=np.float32),
        w1=np.array(p_t["w1"], dtype=np.float32),
        b1=np.array(p_t["b1"], dtype=np.float32),
        w_bin=np.array(p_t["w_bin"], dtype=np.float32),
        b_bin=np.array(p_t["b_bin"], dtype=np.float32),
        w_mode=np.array(p_t["w_mode"], dtype=np.float32),
        b_mode=np.array(p_t["b_mode"], dtype=np.float32),
        threshold=0.5,
        layer_split=20,
        source_model="qwen3-14b-4bit-h20-qat-ternary",
    )
    gate_t.save(OUT_GATE_TERN)
    tern_res = _eval_gate_routing(gate_t, eval_items)
    print(
        f"  Ternary H_20 gate ({OUT_GATE_TERN.stat().st_size / 1024:.1f} KB): {tern_res}",
        flush=True,
    )
    return {
        "fp32_bytes": OUT_GATE_FP32.stat().st_size,
        "fp32": fp_res,
        "ternary_bytes": OUT_GATE_TERN.stat().st_size,
        "ternary": tern_res,
    }


def _row_to_iface_labels(
    r: dict[str, Any], rng: random.Random, *, allow_fmt_wrap: bool
) -> tuple[str, int, int, int, int, int]:
    raw_p = str(r["prompt"]).strip()
    ptypes = list(r.get("param_types") or ["i32"])
    rtype = str(r.get("result_type") or "i32")
    locs = list(r.get("locals") or [])
    has_mem = bool(r.get("has_memory")) or (r.get("memory_pages") is not None)
    sig_id = canonical_sig_id(ptypes, rtype, locs, has_mem)
    loc_bucket = 0 if len(locs) == 0 else (1 if len(locs) <= 2 else 2)
    rtype_id = {"i32": 0, "i64": 1, "f32": 2}.get(rtype, 0)
    fmt_id = 0  # int
    if allow_fmt_wrap and rtype == "i32" and not has_mem:
        u = rng.random()
        if u < 0.08:
            raw_p = f"{raw_p} in hex."
            fmt_id = 1
        elif u < 0.16:
            raw_p = f"Is {raw_p.rstrip('.')}? Answer true or false."
            fmt_id = 2
        elif u < 0.24:
            raw_p = f"Return JSON object for {raw_p.rstrip('.')} with even flag."
            fmt_id = 3
    return raw_p, int(has_mem), loc_bucket, rtype_id, sig_id, fmt_id


def _part2_interface_extractor(backend: MlxQwenResidualBackend) -> dict[str, Any]:
    print(
        "\n=== Part 2: ~2 MB H_20 NeuralInterfaceExtractor (strictly v40 train/val!) ===",
        flush=True,
    )
    rng = random.Random(402)
    train_all = _load_jsonl(V40_TRAIN)
    val_all = _load_jsonl(V40_VAL)

    # Stratified sample across sig_id (0..4) for balanced multi-task training
    by_sig_tr: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in train_all:
        pt = list(r.get("param_types") or ["i32"])
        rt = str(r.get("result_type") or "i32")
        lc = list(r.get("locals") or [])
        hm = bool(r.get("has_memory")) or (r.get("memory_pages") is not None)
        by_sig_tr[canonical_sig_id(pt, rt, lc, hm)].append(r)

    tr_rows: list[tuple[str, int, int, int, int, int]] = []
    for sid in range(5):
        pool = by_sig_tr[sid]
        rng.shuffle(pool)
        for r in pool[:720]:
            tr_rows.append(_row_to_iface_labels(r, rng, allow_fmt_wrap=True))
    rng.shuffle(tr_rows)

    va_pool = list(val_all)
    rng.shuffle(va_pool)
    va_rows = [_row_to_iface_labels(r, rng, allow_fmt_wrap=True) for r in va_pool[:400]]

    def _extract_batch(
        rows: list[tuple[str, int, int, int, int, int]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feats, ym, yl, yr, ys, yf = [], [], [], [], [], []
        for p, hm, lb, rt, sid, fi in rows:
            _, h20 = backend.extract_mid_pair(p)
            feats.append(_pool_features_zero_q(h20))
            ym.append(hm)
            yl.append(lb)
            yr.append(rt)
            ys.append(sid)
            yf.append(fi)
        return (
            np.stack(feats, axis=0),
            np.array(ym, dtype=np.float32),
            np.array(yl, dtype=np.int32),
            np.array(yr, dtype=np.int32),
            np.array(ys, dtype=np.int32),
            np.array(yf, dtype=np.int32),
        )

    t0 = time.perf_counter()
    xtr, ytr_m, ytr_l, ytr_r, ytr_s, ytr_f = _extract_batch(tr_rows)
    xva, yva_m, yva_l, yva_r, yva_s, yva_f = _extract_batch(va_rows)
    print(
        f"  Extracted H_20 for train={len(tr_rows)} val={len(va_rows)} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    d_model = xtr.shape[1] // 2
    hid = 96
    np_rng = np.random.default_rng(402)
    s1 = 1.0 / float(np.sqrt(2 * d_model))
    s2 = 1.0 / float(np.sqrt(hid))
    params = {
        "norm_w": mx.ones((2 * d_model,), dtype=mx.float32),
        "w1": mx.array(np_rng.normal(0.0, s1, (hid, 2 * d_model)).astype(np.float32)),
        "b1": mx.zeros((hid,), dtype=mx.float32),
        "w_mem": mx.array(np_rng.normal(0.0, s2, (1, hid)).astype(np.float32)),
        "b_mem": mx.zeros((1,), dtype=mx.float32),
        "w_locs": mx.array(np_rng.normal(0.0, s2, (3, hid)).astype(np.float32)),
        "b_locs": mx.zeros((3,), dtype=mx.float32),
        "w_rtype": mx.array(np_rng.normal(0.0, s2, (3, hid)).astype(np.float32)),
        "b_rtype": mx.zeros((3,), dtype=mx.float32),
        "w_sig": mx.array(np_rng.normal(0.0, s2, (5, hid)).astype(np.float32)),
        "b_sig": mx.zeros((5,), dtype=mx.float32),
        "w_fmt": mx.array(np_rng.normal(0.0, s2, (4, hid)).astype(np.float32)),
        "b_fmt": mx.zeros((4,), dtype=mx.float32),
    }

    def _ce_mx(logits: mx.array, targets: mx.array) -> mx.array:
        lsm = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return -mx.mean(mx.take_along_axis(lsm, targets[:, None], axis=-1).squeeze(-1))

    def _loss(
        p: dict[str, mx.array],
        x: mx.array,
        ym: mx.array,
        yl: mx.array,
        yr: mx.array,
        ys: mx.array,
        yf: mx.array,
    ) -> mx.array:
        h = _gelu_mx((x * p["norm_w"][None, :]) @ p["w1"].T + p["b1"][None, :])
        lm = (h @ p["w_mem"].T + p["b_mem"][None, :]).squeeze(-1)
        bce = mx.mean(mx.maximum(lm, 0.0) - lm * ym + mx.log(1.0 + mx.exp(-mx.abs(lm))))
        return (
            bce
            + _ce_mx(h @ p["w_locs"].T + p["b_locs"][None, :], yl)
            + _ce_mx(h @ p["w_rtype"].T + p["b_rtype"][None, :], yr)
            + _ce_mx(h @ p["w_sig"].T + p["b_sig"][None, :], ys)
            + _ce_mx(h @ p["w_fmt"].T + p["b_fmt"][None, :], yf)
            + 5e-4 * mx.sum(p["w1"] ** 2)
        )

    xtr_mx = mx.array(xtr, dtype=mx.float32)
    ytr_m_mx = mx.array(ytr_m, dtype=mx.float32)
    ytr_l_mx = mx.array(ytr_l, dtype=mx.int32)
    ytr_r_mx = mx.array(ytr_r, dtype=mx.int32)
    ytr_s_mx = mx.array(ytr_s, dtype=mx.int32)
    ytr_f_mx = mx.array(ytr_f, dtype=mx.int32)

    opt = optim.AdamW(learning_rate=2.5e-3, weight_decay=1e-2)
    lg = mx.value_and_grad(_loss)
    n = len(xtr)
    for _ep in range(45):
        perm = np_rng.permutation(n)
        for s in range(0, n, 128):
            idx = mx.array(perm[s : s + 128], dtype=mx.int32)
            _lv, grads = lg(
                params,
                xtr_mx[idx],
                ytr_m_mx[idx],
                ytr_l_mx[idx],
                ytr_r_mx[idx],
                ytr_s_mx[idx],
                ytr_f_mx[idx],
            )
            opt.update(params, grads)
            mx.eval(params, opt.state)

    ext = NeuralInterfaceExtractor(
        d_model=d_model,
        hidden_dim=hid,
        layer_split=20,
        source_model="qwen3-14b-4bit-h20",
        pool_q=np.zeros((d_model,), dtype=np.float32),
        norm_w=np.array(params["norm_w"], dtype=np.float32),
        w1=np.array(params["w1"], dtype=np.float32),
        b1=np.array(params["b1"], dtype=np.float32),
        w_mem=np.array(params["w_mem"], dtype=np.float32),
        b_mem=np.array(params["b_mem"], dtype=np.float32),
        w_locs=np.array(params["w_locs"], dtype=np.float32),
        b_locs=np.array(params["b_locs"], dtype=np.float32),
        w_rtype=np.array(params["w_rtype"], dtype=np.float32),
        b_rtype=np.array(params["b_rtype"], dtype=np.float32),
        w_sig=np.array(params["w_sig"], dtype=np.float32),
        b_sig=np.array(params["b_sig"], dtype=np.float32),
        w_fmt=np.array(params["w_fmt"], dtype=np.float32),
        b_fmt=np.array(params["b_fmt"], dtype=np.float32),
    )
    ext.save(OUT_IFACE, dtype="float16")

    # Eval on held-out v40_sft_val
    xn = xva * ext.norm_w[None, :]
    h_raw = xn @ ext.w1.T + ext.b1[None, :]
    h = 0.5 * h_raw * (1.0 + np.tanh(0.79788456 * (h_raw + 0.044715 * h_raw**3)))
    acc_m = float(np.mean(((h @ ext.w_mem.T + ext.b_mem).squeeze(-1) >= 0.0) == (yva_m > 0.5)))
    acc_l = float(np.mean(np.argmax(h @ ext.w_locs.T + ext.b_locs, axis=-1) == yva_l))
    acc_r = float(np.mean(np.argmax(h @ ext.w_rtype.T + ext.b_rtype, axis=-1) == yva_r))
    acc_s = float(np.mean(np.argmax(h @ ext.w_sig.T + ext.b_sig, axis=-1) == yva_s))
    acc_f = float(np.mean(np.argmax(h @ ext.w_fmt.T + ext.b_fmt, axis=-1) == yva_f))
    res = {
        "bytes": OUT_IFACE.stat().st_size,
        "train_n": len(tr_rows),
        "val_n": len(va_rows),
        "val_mem_acc": round(acc_m, 4),
        "val_locs_acc": round(acc_l, 4),
        "val_rtype_acc": round(acc_r, 4),
        "val_sig_acc": round(acc_s, 4),
        "val_fmt_acc": round(acc_f, 4),
    }
    print(
        f"  NeuralInterfaceExtractor ({OUT_IFACE.stat().st_size / 1024 / 1024:.2f} MiB): {res}",
        flush=True,
    )
    return res


def _part3_readout_check(backend: MlxQwenResidualBackend) -> dict[str, Any]:
    print("\n=== Part 3: Readout Projector Fidelity at layer_end=20 (30 payloads) ===", flush=True)
    probes = [
        ("Compute 19 + 23.", "42"),
        ("Compute 100 - 37.", "63"),
        ("Compute 12 * 11.", "132"),
        ("Compute 5 - 19.", "-14"),
        ("Compute 0 - 1024.", "-1024"),
        ("Compute 999 * 999.", "998001"),
        ("Compute 0.", "0"),
        ("Compute 1.", "1"),
        ("Compute 1234567.", "1234567"),
        ("Compute -777.", "-777"),
        ("Compute 16 + 15 in hex.", "0x1f"),
        ("Compute 255 in hex.", "0xff"),
        ("Compute 4096 in hex.", "0x1000"),
        ("Compute 42 in hex.", "0x2a"),
        ("Compute 10 + 6 in hex.", "0x10"),
        ("Compute 65535 in hex.", "0xffff"),
        ("Is 9 > 4? Answer true or false.", "true"),
        ("Is 2 > 10? Answer true or false.", "false"),
        ("Is 7 == 7? Answer true or false.", "true"),
        ("Is 7 == 8? Answer true or false.", "false"),
        ("Is 100 <= 50? Answer true or false.", "false"),
        ("Is 12 >= 12? Answer true or false.", "true"),
        ("Return JSON object for 11 * 12 with even flag.", '{"value":132,"even":true}'),
        ("Return JSON object for 11 * 13 with even flag.", '{"value":143,"even":false}'),
        ("Return JSON object for 50 + 50 with even flag.", '{"value":100,"even":true}'),
        ("Return JSON object for 7 + 8 with even flag.", '{"value":15,"even":false}'),
        ("Return JSON object for 0 with even flag.", '{"value":0,"even":true}'),
        ("Return JSON object for -5 with even flag.", '{"value":-5,"even":false}'),
        ("Compute 48 + 52.", "100"),
        ("Compute 2^10.", "1024"),
    ]
    candidates = {
        "v33_trained": BackboneVocabResultProjector.load(V33_PROJ),
        "identity_init": BackboneVocabResultProjector.identity_init(
            5120, source_model="qwen3-14b-h20-id"
        ),
    }
    stats: dict[str, Any] = {}
    best_name = None
    best_ok = -1
    for name, proj in candidates.items():
        ok = 0
        misses = []
        for prompt, payload in probes:
            protos = backend.extract_layer_split_token_prototypes(f" ⟦{payload}⟧")
            inj = proj.project_prototypes(protos)
            ro = backend.stream_interleaved_readout(
                f"{prompt}\nResult:",
                injected_tokens=inj,
                max_new_tokens=24,
                stop_token_ids=(198,),
            )
            got = str(ro.get("text") or "").strip()
            if got == payload:
                ok += 1
            else:
                misses.append({"want": payload, "got": got})
        stats[name] = {"exact": f"{ok}/{len(probes)}", "ok": ok, "misses": misses[:8]}
        print(f"  [{name}] exact={ok}/{len(probes)} misses={misses[:4]}", flush=True)
        if ok > best_ok:
            best_ok = ok
            best_name = name
    if best_name is not None:
        candidates[best_name].save(OUT_PROJ, dtype="float32")
    stats["winner"] = best_name
    return stats


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    backend = MlxQwenResidualBackend(
        MODEL_DIR,
        layer_start=16,
        layer_end=20,
        max_enc_len=96,
        load_upper_tail=True,
    )
    try:
        res_gate = _part1_h20_gates(backend)
        res_iface = _part2_interface_extractor(backend)
        res_proj = _part3_readout_check(backend)
    finally:
        backend.close()

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "h20_gates": res_gate,
        "h20_interface_extractor": res_iface,
        "h20_readout_projector": res_proj,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    # Upload all 3 new H_20 auxiliary assets to private swolf616/vectorcompiler-v13
    py_hf = "/opt/homebrew/Cellar/hf/2.8.0/libexec/bin/python"
    subprocess.run(
        [
            py_hf,
            "-c",
            (
                "from huggingface_hub import HfApi; api = HfApi(); "
                "api.upload_folder(folder_path='/tmp/vc-cache/v40', "
                "repo_id='swolf616/vectorcompiler-v13', repo_type='model', "
                "allow_patterns=['qwen3_14b_v40_h20_*.safetensors', 'h20_local_heads_summary.json'], "
                "commit_message='feat(v40): H_20 FP32+ternary gates, 2MB neural interface extractor, H_20 readout projector')"
            ),
        ],
        check=True,
    )
    print("Uploaded H_20 auxiliary heads to swolf616/vectorcompiler-v13!", flush=True)


if __name__ == "__main__":
    main()
