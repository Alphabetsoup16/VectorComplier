# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7.0",
#   "transformers>=4.49.0,<6.0.0",
#   "safetensors>=0.4.5",
#   "huggingface_hub>=0.28.0",
#   "numpy>=1.26.0",
# ]
# ///
"""Reproducible parity and profiling verification harness for Issue #12 (v8.0).

Runs fixed-batch warmup + timed measurements on CUDA or CPU comparing:
  1. RLOO on-device shadow reference adapter (``forward_batch_with_ref_state``) vs
     legacy CPU snapshot/restore (trainable keys, logits, masked KL, gradients,
     1-step AdamW params, median/p95 ms, peak memory delta).
  2. SFT ``same_step`` length-aware microbatching (exact per-token weights) vs
     unbucketed ``none`` (padding fraction, median/p95 step ms, useful target tok/s,
     gradients, 1-step AdamW params).
  3. Analytical 3-action masked log-prob & KL check against ``_masked_kl_and_logp``.
  4. Optional execution of ``train_v40_sft_cloud.py --self-test`` and
     ``train_v40_rloo_cloud.py --self-test``.

Pure-Python helpers avoid importing ``torch`` at module import time so CLI/schema
tests run cleanly on lean local environments.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

MLX_DIR = Path(__file__).resolve().parents[1]
if str(MLX_DIR) not in sys.path:
    sys.path.insert(0, str(MLX_DIR))

DEFAULT_LOGIT_TOL = 1e-6
DEFAULT_GRAD_TOL = 1e-5
DEFAULT_LOGP_TOL = 1e-6


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--backbone", default="")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--layer-split", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--logit-tol", type=float, default=DEFAULT_LOGIT_TOL)
    parser.add_argument("--grad-tol", type=float, default=DEFAULT_GRAD_TOL)
    parser.add_argument("--logp-tol", type=float, default=DEFAULT_LOGP_TOL)
    parser.add_argument("--run-self-tests", action="store_true", default=True)
    parser.add_argument("--no-self-tests", action="store_false", dest="run_self_tests")
    parser.add_argument("--out", type=Path, default=Path("/tmp/v80_parity_and_profile.json"))
    parser.add_argument("--hf-results-repo", default="")
    parser.add_argument("--hf-results-path", default="")
    return parser.parse_args(argv)


def generate_skewed_length_pairs(
    n_rows: int,
    *,
    seed: int = 11,
    p_min: int = 8,
    p_max: int = 140,
    w_min: int = 6,
    w_max: int = 110,
) -> list[tuple[int, int]]:
    """Generate deterministic length-skewed ``(prompt_len, target_len)`` pairs."""
    if n_rows < 1 or p_min < 1 or w_min < 1 or p_max < p_min or w_max < w_min:
        raise ValueError("invalid length generator parameters")
    rng = random.Random(seed)
    pairs: list[tuple[int, int]] = []
    for i in range(n_rows):
        if i % 3 == 0:
            p = rng.randint(p_min, min(p_max, p_min + 24))
            w = rng.randint(w_min, min(w_max, w_min + 18))
        elif i % 3 == 1:
            p = rng.randint(max(p_min, p_max - 36), p_max)
            w = rng.randint(max(w_min, w_max - 28), w_max)
        else:
            p = rng.randint(p_min, p_max)
            w = rng.randint(w_min, w_max)
        pairs.append((p, w))
    return pairs


def pct_ms(vals: Sequence[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(float(v) for v in vals)
    if len(s) == 1:
        return round(s[0], 4)
    pos = (len(s) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return round(s[lo], 4)
    frac = pos - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 4)


def evaluate_parity_gates(
    *,
    rloo_diffs: dict[str, Any],
    sft_diffs: dict[str, Any],
    logp_check: dict[str, Any],
    self_tests: dict[str, Any] | None,
    logit_tol: float = DEFAULT_LOGIT_TOL,
    grad_tol: float = DEFAULT_GRAD_TOL,
    logp_tol: float = DEFAULT_LOGP_TOL,
) -> tuple[bool, list[str]]:
    """Return ``(all_passed, failure_reasons)`` across all parity checks."""
    failures: list[str] = []
    if not rloo_diffs.get("keys_match", False):
        failures.append("rloo trainable snapshot keys mismatch")
    for key in ("max_logit_diff", "max_kl_diff"):
        val = float(rloo_diffs.get(key, math.inf))
        if not (math.isfinite(val) and val <= logit_tol):
            failures.append(f"rloo {key}={val} > {logit_tol}")
    for key in ("max_grad_diff", "max_param_diff"):
        val = float(rloo_diffs.get(key, math.inf))
        if not (math.isfinite(val) and val <= grad_tol):
            failures.append(f"rloo {key}={val} > {grad_tol}")
    for key in ("max_grad_diff", "max_param_diff"):
        val = float(sft_diffs.get(key, math.inf))
        if not (math.isfinite(val) and val <= grad_tol):
            failures.append(f"sft {key}={val} > {grad_tol}")
    lp_diff = float(logp_check.get("max_logp_diff", math.inf))
    kl_diff = float(logp_check.get("max_kl_diff", math.inf))
    if not (math.isfinite(lp_diff) and lp_diff <= logp_tol):
        failures.append(f"3-action max_logp_diff={lp_diff} > {logp_tol}")
    if not (math.isfinite(kl_diff) and kl_diff <= logp_tol):
        failures.append(f"3-action max_kl_diff={kl_diff} > {logp_tol}")
    if self_tests is not None:
        for name, st in self_tests.items():
            if not st.get("passed", False):
                failures.append(f"self-test failed: {name}")
    return (len(failures) == 0), failures


def build_report(
    *,
    device_name: str,
    args: argparse.Namespace,
    rloo_ref_bench: dict[str, Any],
    sft_bucket_bench: dict[str, Any],
    logp_check: dict[str, Any],
    self_tests: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble structured JSON report with parity gate evaluation."""
    passed, failures = evaluate_parity_gates(
        rloo_diffs=rloo_ref_bench["diffs"],
        sft_diffs=sft_bucket_bench["diffs"],
        logp_check=logp_check,
        self_tests=self_tests,
        logit_tol=args.logit_tol,
        grad_tol=args.grad_tol,
        logp_tol=args.logp_tol,
    )
    return {
        "schema_version": 1,
        "milestone": "issue12_v80_parity_and_profile",
        "device": device_name,
        "backbone": args.backbone or f"synthetic_qwen2_{args.num_layers}L_d{args.hidden_size}",
        "config": {
            "warmup": args.warmup,
            "steps": args.steps,
            "seed": args.seed,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "layer_split": args.layer_split,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "logit_tol": args.logit_tol,
            "grad_tol": args.grad_tol,
            "logp_tol": args.logp_tol,
        },
        "parity_passed": passed,
        "failures": failures,
        "self_tests": self_tests,
        "rloo_ref_adapter": rloo_ref_bench,
        "sft_same_step_bucketing": sft_bucket_bench,
        "analytical_3_action_logp": logp_check,
    }


def _sync(device: Any, torch: Any) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_mb(device: Any, torch: Any) -> float | None:
    if device.type != "cuda":
        return None
    return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)


def _run_trainer_self_tests() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, script in (
        ("sft_self_test", MLX_DIR / "train_v40_sft_cloud.py"),
        ("rloo_self_test", MLX_DIR / "train_v40_rloo_cloud.py"),
    ):
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(script), "--self-test"],
            capture_output=True,
            text=True,
            check=False,
        )
        out[label] = {
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "seconds": round(time.perf_counter() - t0, 2),
            "stdout_tail": proc.stdout.strip().splitlines()[-3:],
            "stderr_tail": proc.stderr.strip().splitlines()[-5:] if proc.returncode != 0 else [],
        }
    return out


def _load_backbone(args: argparse.Namespace, device: Any) -> tuple[Any, int, int]:
    import torch
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

    if args.backbone:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            args.backbone, dtype=dtype, attn_implementation="sdpa"
        ).to(device)
        n_layers = int(model.config.num_hidden_layers)
        d_model = int(model.config.hidden_size)
        layer_split = min(args.layer_split, max(1, n_layers - 1))
    else:
        n_layers = int(args.num_layers)
        d_model = int(args.hidden_size)
        n_heads = max(2, min(8, d_model // 32))
        while d_model % n_heads != 0:
            n_heads -= 1
        cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=d_model,
            intermediate_size=d_model * 2,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=max(1, n_heads // 2),
            max_position_embeddings=512,
        )
        model = Qwen2ForCausalLM(cfg).to(device)
        layer_split = min(args.layer_split, max(1, n_layers - 1))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, layer_split, d_model


def _bench_rloo_ref_adapter(
    base_model: Any,
    layer_split: int,
    d_model: int,
    device: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    import torch
    import train_v40_rloo_cloud as rloo_mod

    torch.manual_seed(args.seed)
    act_dtype = next(base_model.parameters()).dtype
    head = rloo_mod._DepthAwareNativeHead(
        base_model,
        layer_split=layer_split,
        rank=8 if not args.backbone else 32,
        alpha=16.0 if not args.backbone else 64.0,
        num_think=4 if not args.backbone else 8,
        use_ckpt=False,
        device=device,
        act_dtype=act_dtype,
    )
    old_keys = {k for k in head.state_dict() if not k.startswith("inner.")}
    snap_cpu = head.snapshot_trainable_cpu()
    snap_dev = head.snapshot_trainable_device()
    keys_match = set(snap_cpu.keys()) == old_keys and set(snap_dev.keys()) == old_keys

    # Perturb live adapter so cur != ref
    with torch.no_grad():
        for name, p in head.named_parameters():
            if not name.startswith("inner."):
                p.add_(torch.randn_like(p) * 0.03)
    cur_init_cpu = head.snapshot_trainable_cpu()

    bsz = args.batch_size
    p_len = 48
    w_len = 32
    hp = torch.randn(bsz, p_len, d_model, dtype=torch.float32)
    vp = torch.ones((bsz, p_len), dtype=torch.bool)
    vp[0, :12] = False
    sids = torch.arange(bsz, dtype=torch.long, device=device) % 4
    winp = torch.randint(2, rloo_mod.TYPED_VOCAB_SIZE, (bsz, w_len), device=device)
    acts = torch.randint(2, rloo_mod.TYPED_VOCAB_SIZE, (bsz, w_len), device=device)
    vm = torch.zeros((bsz, w_len, rloo_mod.TYPED_VOCAB_SIZE), dtype=torch.bool, device=device)
    vm[:, :, :16] = True
    vm.scatter_(2, acts.unsqueeze(2), True)
    sm = torch.ones((bsz, w_len), dtype=torch.float32, device=device)
    adv = torch.linspace(-1.0, 1.0, bsz, device=device).unsqueeze(1)

    def _ref_cpu() -> Any:
        cur_state = head.snapshot_trainable_cpu()
        head.restore_trainable_cpu(snap_cpu)
        head.eval()
        with torch.no_grad():
            out = head.forward_batch(hp, vp, sids, winp).detach()
        head.restore_trainable_cpu(cur_state)
        head.train()
        return out

    def _ref_dev() -> Any:
        return head.forward_batch_with_ref_state(snap_dev, hp, vp, sids, winp)

    # Parity check (logits, KL, grads, 1-step AdamW params)
    ref_log_cpu = _ref_cpu()
    ref_log_dev = _ref_dev()
    max_logit_diff = float((ref_log_cpu - ref_log_dev).abs().max().item())

    def _run_step(ref_log: Any) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        head.restore_trainable_cpu(cur_init_cpu)
        head.train()
        opt = torch.optim.AdamW(
            [p for n, p in head.named_parameters() if not n.startswith("inner.")], lr=1e-4
        )
        opt.zero_grad(set_to_none=True)
        cur_log = head.forward_batch(hp, vp, sids, winp)
        tlp, kl = rloo_mod._masked_kl_and_logp(cur_log, ref_log, acts, vm)
        loss = (-(tlp * adv * sm).sum() + 0.06 * (kl * sm).sum()) / sm.sum()
        loss.backward()
        grads = {
            n: p.grad.detach().clone()
            for n, p in head.named_parameters()
            if not n.startswith("inner.") and p.grad is not None
        }
        opt.step()
        params = {
            n: p.detach().clone() for n, p in head.named_parameters() if not n.startswith("inner.")
        }
        return kl.detach().clone(), grads, params

    kl_cpu, g_cpu, p_cpu = _run_step(ref_log_cpu)
    kl_dev, g_dev, p_dev = _run_step(ref_log_dev)
    max_kl_diff = float((kl_cpu - kl_dev).abs().max().item())
    max_grad_diff = max(float((g_cpu[k] - g_dev[k]).abs().max().item()) for k in g_cpu)
    max_param_diff = max(float((p_cpu[k] - p_dev[k]).abs().max().item()) for k in p_cpu)
    head.restore_trainable_cpu(cur_init_cpu)

    # Fixed-batch timing (CPU swap vs on-device shadow ref)
    def _time_fn(fn: Any) -> tuple[list[float], float | None]:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(args.warmup):
            _sync(device, torch)
            fn()
            _sync(device, torch)
        ms: list[float] = []
        for _ in range(args.steps):
            _sync(device, torch)
            t0 = time.perf_counter()
            fn()
            _sync(device, torch)
            ms.append((time.perf_counter() - t0) * 1000.0)
        return ms, _peak_mb(device, torch)

    cpu_ms, cpu_mem = _time_fn(_ref_cpu)
    dev_ms, dev_mem = _time_fn(_ref_dev)
    cpu_p50 = pct_ms(cpu_ms, 50)
    dev_p50 = pct_ms(dev_ms, 50)
    speedup = round(cpu_p50 / max(1e-6, dev_p50), 3) if (cpu_p50 and dev_p50) else None
    adapter_mb_fp32 = round(sum(t.numel() * t.element_size() for t in snap_dev.values()) / 1e6, 2)
    return {
        "diffs": {
            "keys_match": keys_match,
            "max_logit_diff": max_logit_diff,
            "max_kl_diff": max_kl_diff,
            "max_grad_diff": max_grad_diff,
            "max_param_diff": max_param_diff,
        },
        "measured_timings": {
            "cpu_swap_ms_p50": cpu_p50,
            "cpu_swap_ms_p95": pct_ms(cpu_ms, 95),
            "device_ref_ms_p50": dev_p50,
            "device_ref_ms_p95": pct_ms(dev_ms, 95),
            "speedup_x": speedup,
        },
        "memory": {
            "adapter_resident_mb": adapter_mb_fp32,
            "cpu_swap_peak_mb": cpu_mem,
            "device_ref_peak_mb": dev_mem,
        },
    }


def _bench_sft_same_step(
    base_model: Any,
    layer_split: int,
    d_model: int,
    device: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    import train_v40_sft_cloud as sft_mod

    from tools.batch_audit import build_same_step_microbatches, plan

    torch.manual_seed(args.seed + 101)
    n_rows = args.batch_size * args.grad_accum * 2
    think_toks = 4 if not args.backbone else 8
    act_dtype = next(base_model.parameters()).dtype
    lengths = generate_skewed_length_pairs(n_rows, seed=args.seed)
    audit_res = plan(
        lengths, batch=args.batch_size, accum=args.grad_accum, seed=args.seed, think=think_toks
    )

    head = sft_mod._DepthAwareNativeHead(
        base_model,
        layer_split=layer_split,
        rank=8 if not args.backbone else 32,
        alpha=16.0 if not args.backbone else 64.0,
        num_think=think_toks,
        use_ckpt=False,
        device=device,
        act_dtype=act_dtype,
    )
    with torch.no_grad():
        for name, p in head.named_parameters():
            if name.endswith(".1.weight"):
                p.normal_(std=0.03)
    init_state = {
        n: p.detach().clone() for n, p in head.named_parameters() if not n.startswith("inner.")
    }

    h_tr = [torch.randn(p_len, d_model, dtype=torch.float32) for p_len, _ in lengths]
    rows = [
        {"ids": [1, *[(i * 7 + j) % 100 + 3 for j in range(w_len - 1)], 2]}
        for i, (_, w_len) in enumerate(lengths)
    ]
    step_order = list(range(args.batch_size * args.grad_accum))

    def _pack_mb(mb: list[int]) -> tuple[Any, Any, Any, Any, Any]:
        max_p = max(int(h_tr[i].shape[0]) for i in mb)
        tlist = [
            [1, *[int(x) for x in rows[i]["ids"] if 2 <= int(x) < sft_mod.TYPED_VOCAB_SIZE]]
            for i in mb
        ]
        max_w = max(len(t) for t in tlist)
        hp = torch.zeros((len(mb), max_p, d_model), dtype=torch.float32)
        vp = torch.zeros((len(mb), max_p), dtype=torch.bool)
        winp = torch.zeros((len(mb), max_w - 1), dtype=torch.long)
        wtgt = torch.full((len(mb), max_w - 1), -100, dtype=torch.long)
        sids = torch.tensor([i % 4 for i in mb], dtype=torch.long, device=device)
        for j, idx in enumerate(mb):
            L = int(h_tr[idx].shape[0])
            hp[j, max_p - L :, :] = h_tr[idx]
            vp[j, max_p - L :] = True
            tk = tlist[j]
            wl = len(tk) - 1
            winp[j, :wl] = torch.tensor(tk[:-1], dtype=torch.long)
            wtgt[j, :wl] = torch.tensor(tk[1:], dtype=torch.long)
        return hp, vp, sids, winp.to(device), wtgt.to(device)

    def _restore_init() -> None:
        with torch.no_grad():
            for n, p in head.named_parameters():
                if n in init_state:
                    p.copy_(init_state[n])

    mbs_none = [
        step_order[i : i + args.batch_size] for i in range(0, len(step_order), args.batch_size)
    ]
    mbs_bkt, w_map = build_same_step_microbatches(
        lengths,
        step_order,
        args.batch_size,
        args.grad_accum,
        random.Random(args.seed),
        think=think_toks,
    )
    useful_toks = sum(lengths[i][1] for i in step_order)

    def _step(mbs: list[list[int]], use_w: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        _restore_init()
        head.train()
        opt = torch.optim.AdamW(
            [p for n, p in head.named_parameters() if not n.startswith("inner.")], lr=1e-4
        )
        opt.zero_grad(set_to_none=True)
        for mb in mbs:
            hp, vp, sids, winp, wtgt = _pack_mb(mb)
            lg = head.forward_batch(hp, vp, sids, winp)
            if use_w:
                loss = sft_mod._compute_weighted_ce_loss(lg, wtgt, [w_map[i] for i in mb])
                loss.backward()
            else:
                loss = F.cross_entropy(
                    lg.reshape(-1, sft_mod.TYPED_VOCAB_SIZE),
                    wtgt.reshape(-1),
                    ignore_index=-100,
                )
                (loss / float(args.grad_accum)).backward()
        grads = {
            n: p.grad.detach().clone()
            for n, p in head.named_parameters()
            if not n.startswith("inner.") and p.grad is not None
        }
        opt.step()
        params = {
            n: p.detach().clone() for n, p in head.named_parameters() if not n.startswith("inner.")
        }
        return grads, params

    g_none, p_none = _step(mbs_none, False)
    g_bkt, p_bkt = _step(mbs_bkt, True)
    max_grad_diff = max(float((g_none[k] - g_bkt[k]).abs().max().item()) for k in g_none)
    max_param_diff = max(float((p_none[k] - p_bkt[k]).abs().max().item()) for k in p_none)

    # Timed runs (cap to modest count on CPU so synthetic run finishes quickly)
    n_warm = min(args.warmup, 3) if device.type == "cpu" else args.warmup
    n_step = min(args.steps, 8) if device.type == "cpu" else args.steps

    def _time_mode(mbs: list[list[int]], use_w: bool) -> list[float]:
        for _ in range(n_warm):
            _sync(device, torch)
            _step(mbs, use_w)
            _sync(device, torch)
        ms: list[float] = []
        for _ in range(n_step):
            _sync(device, torch)
            t0 = time.perf_counter()
            _step(mbs, use_w)
            _sync(device, torch)
            ms.append((time.perf_counter() - t0) * 1000.0)
        return ms

    none_ms = _time_mode(mbs_none, False)
    bkt_ms = _time_mode(mbs_bkt, True)
    none_p50 = pct_ms(none_ms, 50)
    bkt_p50 = pct_ms(bkt_ms, 50)
    return {
        "diffs": {
            "max_grad_diff": max_grad_diff,
            "max_param_diff": max_param_diff,
        },
        "padding_audit": audit_res,
        "measured_timings": {
            "timed_warmup": n_warm,
            "timed_steps": n_step,
            "none_step_ms_p50": none_p50,
            "none_step_ms_p95": pct_ms(none_ms, 95),
            "same_step_ms_p50": bkt_p50,
            "same_step_ms_p95": pct_ms(bkt_ms, 95),
            "none_useful_toks_per_sec": round(useful_toks / max(1e-6, none_p50 / 1000.0), 1)
            if none_p50
            else None,
            "same_step_useful_toks_per_sec": round(useful_toks / max(1e-6, bkt_p50 / 1000.0), 1)
            if bkt_p50
            else None,
            "speedup_x": round(none_p50 / max(1e-6, bkt_p50), 3)
            if (none_p50 and bkt_p50)
            else None,
        },
    }


def _check_3_action_masked_logp(device: Any) -> dict[str, Any]:
    import numpy as np
    import torch
    import train_v40_rloo_cloud as rloo_mod

    raw = np.array([-1.2, 1.5, 2.3, -0.4, 4.1], dtype=np.float32)
    valid_ids = [0, 2, 3]
    max_lv = max(float(raw[v]) for v in valid_ids)
    raw_v = np.array([float(raw[v]) - max_lv for v in valid_ids], dtype=np.float64)
    lse = math.log(float(np.exp(raw_v).sum()))

    max_lp_diff = 0.0
    max_kl_diff = 0.0
    cur_t = torch.from_numpy(raw[None, None, :].copy()).to(dtype=torch.float32, device=device)
    ref_t = cur_t.clone()
    vm = torch.zeros((1, 1, 5), dtype=torch.bool, device=device)
    for v in valid_ids:
        vm[0, 0, v] = True
    for act in valid_ids:
        expected = float((float(raw[act]) - max_lv) - lse)
        act_t = torch.tensor([[act]], dtype=torch.long, device=device)
        tlp, kl = rloo_mod._masked_kl_and_logp(cur_t, ref_t, act_t, vm)
        max_lp_diff = max(max_lp_diff, abs(float(tlp.item()) - expected))
        max_kl_diff = max(max_kl_diff, abs(float(kl.item())))
    return {
        "valid_actions": valid_ids,
        "max_logp_diff": max_lp_diff,
        "max_kl_diff": max_kl_diff,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import torch

    dev_str = (
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    device = torch.device(dev_str)
    print(f"[v80-verify] device={device} warmup={args.warmup} steps={args.steps}", flush=True)

    self_tests = _run_trainer_self_tests() if args.run_self_tests else None
    base_model, layer_split, d_model = _load_backbone(args, device)
    rloo_bench = _bench_rloo_ref_adapter(base_model, layer_split, d_model, device, args)
    sft_bench = _bench_sft_same_step(base_model, layer_split, d_model, device, args)
    logp_check = _check_3_action_masked_logp(device)

    report = build_report(
        device_name=str(device),
        args=args,
        rloo_ref_bench=rloo_bench,
        sft_bucket_bench=sft_bench,
        logp_check=logp_check,
        self_tests=self_tests,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)

    token = os.environ.get("HF_TOKEN")
    if token and args.hf_results_repo and args.hf_results_path:
        from huggingface_hub import HfApi

        HfApi(token=token).upload_file(
            path_or_fileobj=str(args.out),
            path_in_repo=args.hf_results_path,
            repo_id=args.hf_results_repo,
            repo_type="dataset",
            commit_message=f"feat(v8.0): parity & profile verification ({device})",
        )
    return 0 if report["parity_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
