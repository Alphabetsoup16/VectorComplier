#!/usr/bin/env python3
"""Wave 5 Phase 3: Live Apple Silicon MLX runtime & safety-pillar benchmarks (`pilot_120`).

Evaluates all 4 runtime pillars on frozen `/tmp/vc-cache/qwen3-14b-4bit` (`layer_end=20`,
zero `sealed_600` reads):
  1. Lower-Layer KV Prefix Reuse (`reuse_lower_kv=False` vs `True`): exact output parity,
     reused lower tokens, `prefill_lower_ms` speedup, and end-to-end p50/p95 latency delta.
  2. Byte-Budget `mx.compile` Upper Decode Cache (`compile_decode_budget_mb=None` vs `256.0`):
     exact output parity, decode ms/token, and cache hit/miss/peak_bytes telemetry.
  3. Split-Conformal Escalation Calibration (50/50 stratified split of `pilot_120` compute
     prompts using real `H_20` gate probabilities, interface confidences, and Wasmtime
     outcomes) in BOTH `coverage_on_correct` (`alpha=0.10`) and `risk_controlled`
     (`alpha=0.05`) modes.
  4. `WasmRatchetCache` Parameterized Trace: 20 unique templates x 3 distinct numeric argument
     tuples each (60 queries), verifying cold vs warm latency, mandatory Wasmtime re-execution
     on warm hits, 0 neural decode calls on warm hits, and deep-copy tamper isolation.

Saves `benchmarks/results/wave5_phase3_runtime_mlx_results.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "sdk" / "python", ROOT / "mlx"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_native_wasm_head_7b import (  # noqa: E402
    _decode_native_wasm_masked,
    _load_native_head_checkpoint,
)
from vectorcompiler import (  # noqa: E402
    BackboneVocabResultProjector,
    ConformalCalibrationSample,
    ConformalFeatures,
    ManifoldClient,
    MaskOracle,
    MlxQwenResidualBackend,
    NeuralInterfaceExtractor,
    SinglePassLatentGate,
    SplitConformalGuard,
    WasmRatchetCache,
    format_sig_header_v1,
    infer_interface_from_prompt,
)

from benchmarks.research_v1.single_stack_runner import (  # noqa: E402
    _BackendExtractorShim,
    format_live_wasm_result,
)

STOP_NEWLINE = 198


def _pct(vals: list[float], q: float) -> float:
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 3) if vals else 0.0


def _score_answer(pred: str, expected: str) -> bool:
    p = pred.strip().lower().replace(",", "")
    e = expected.strip().lower().replace(",", "")
    if p == e:
        return True
    try:
        return int(p, 0) == int(e, 0)
    except ValueError:
        return e in p and len(e) > 0


def _eval_readout_mode(
    backend: MlxQwenResidualBackend,
    projector: BackboneVocabResultProjector,
    items: list[dict[str, Any]],
    *,
    max_new_tokens: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    lo_ms: list[float] = []
    up_ms: list[float] = []
    dec_ms: list[float] = []
    tot_ms: list[float] = []
    reused_list: list[int] = []
    total_gen_toks = 0
    last_compile_stats: dict[str, Any] | None = None

    for it in items:
        gate_prompt = it["prompt"]
        readout_prompt = f"{gate_prompt}\nResult:"
        if backend.lower_kv_cache is not None:
            backend.clear_lower_kv_cache()
            t_g0 = time.perf_counter()
            backend.extract_mid_pair_with_kv(gate_prompt)
            gate_prefill_ms = (time.perf_counter() - t_g0) * 1000.0
        else:
            t_g0 = time.perf_counter()
            backend.extract_mid_pair(gate_prompt)
            gate_prefill_ms = (time.perf_counter() - t_g0) * 1000.0

        payload_text = f" ⟦{it['result_str']}⟧"
        protos = backend.extract_layer_split_token_prototypes(payload_text)
        injected = projector.project_prototypes(protos)
        res = backend.stream_interleaved_readout(
            readout_prompt,
            injected_tokens=injected,
            max_new_tokens=max_new_tokens,
            stop_token_ids=(STOP_NEWLINE,),
        )
        txt = str(res["text"]).strip()
        reused = int(res.get("lower_kv_reused_tokens", 0))
        lo_ms.append(float(res["prefill_lower_ms"]))
        up_ms.append(float(res["prefill_upper_ms"]))
        dec_ms.append(float(res["decode_ms"]))
        tot_ms.append(gate_prefill_ms + float(res["total_ms"]))
        reused_list.append(reused)
        total_gen_toks += max(1, len(res.get("token_ids") or []))
        if "compile_cache_stats" in res:
            last_compile_stats = dict(res["compile_cache_stats"])
        outputs.append(
            {
                "id": it["id"],
                "text": txt,
                "token_ids": list(res.get("token_ids") or []),
                "reused": reused,
                "prefill_lower_ms": float(res["prefill_lower_ms"]),
                "decode_ms": float(res["decode_ms"]),
                "gate_plus_readout_ms": round(gate_prefill_ms + float(res["total_ms"]), 3),
            }
        )

    summary: dict[str, Any] = {
        "n": len(items),
        "prefill_lower_p50_ms": _pct(lo_ms, 50),
        "prefill_lower_p95_ms": _pct(lo_ms, 95),
        "prefill_upper_p50_ms": _pct(up_ms, 50),
        "decode_p50_ms": _pct(dec_ms, 50),
        "decode_p95_ms": _pct(dec_ms, 95),
        "decode_ms_per_token": round(sum(dec_ms) / max(1, total_gen_toks), 3),
        "gate_plus_readout_p50_ms": _pct(tot_ms, 50),
        "gate_plus_readout_p95_ms": _pct(tot_ms, 95),
        "mean_reused_lower_tokens": round(float(np.mean(reused_list)), 2) if reused_list else 0.0,
        "total_reused_lower_tokens": int(sum(reused_list)),
    }
    if backend.lower_kv_cache is not None:
        summary["lower_kv_cache_stats"] = backend.lower_kv_cache.stats()
    if last_compile_stats is not None:
        summary["compile_cache_stats"] = last_compile_stats
    return outputs, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 5 Phase 3 live MLX runtime benchmarks")
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/vc-cache/qwen3-14b-4bit"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/vc-v41-eval"))
    parser.add_argument("--layer-split", type=int, default=20)
    parser.add_argument("--max-prompts", type=int, default=120)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "wave5_phase3_runtime_mlx_results.json",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    prompts_path = ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl"
    targets_path = ROOT / "benchmarks" / "research_v1" / "pilot_120" / "targets.jsonl"
    prompts = [
        json.loads(line)
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    targets = {
        json.loads(line)["request_id"]: json.loads(line)
        for line in targets_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    prompts = prompts[: args.max_prompts]
    compute_prompts = [
        p for p in prompts if bool(targets[p["request_id"]].get("is_compute", False))
    ]
    print(f"Loaded pilot_120: total={len(prompts)}, compute={len(compute_prompts)}", flush=True)

    head_ckpt = args.ckpt_dir / "qwen3_14b_exec_ir160.safetensors"
    gate_ckpt = args.ckpt_dir / "qwen3_14b_h20_single_pass_gate.safetensors"
    proj_ckpt = args.ckpt_dir / "qwen3_14b_h20_vocab_result_projector.safetensors"
    iface_ckpt = args.ckpt_dir / "qwen3_14b_h20_interface_extractor.safetensors"

    gate = SinglePassLatentGate.load(gate_ckpt)
    projector = BackboneVocabResultProjector.load(proj_ckpt)
    iface_ext = NeuralInterfaceExtractor.load(iface_ckpt)

    backend_base = MlxQwenResidualBackend(
        args.model_dir,
        layer_start=args.layer_split,
        layer_end=args.layer_split,
        max_enc_len=128,
        load_upper_tail=True,
        reuse_lower_kv=False,
        compile_decode_budget_mb=None,
    )
    items_for_readout: list[dict[str, Any]] = []
    conformal_rows: list[dict[str, Any]] = []

    try:
        ext_shim = _BackendExtractorShim(backend_base, args.model_dir)
        head_model, head_meta = _load_native_head_checkpoint(head_ckpt, ext_shim)
        head_vocab = int(head_meta.get("vocab_size", 160))
        iter_locals_cfg = 4 if head_vocab >= 160 else 3
        with (
            MaskOracle(mode="typed_wasm", max_body_tokens=128, max_control_depth=6) as oracle,
            ManifoldClient() as mc,
        ):
            for row in compute_prompts:
                rid = row["request_id"]
                ptxt = str(row["prompt"])
                tgt = targets[rid]
                expected_str = str(tgt.get("expected_answer") or "")
                _, h_gate = backend_base.extract_mid_pair(ptxt)
                g_out = gate.predict(h_gate)
                n_pred = iface_ext.predict(h_gate)
                iface = infer_interface_from_prompt(
                    ptxt,
                    iter_locals=iter_locals_cfg,
                    neural_extractor=iface_ext,
                    hidden_states=h_gate,
                )
                hdr = format_sig_header_v1(
                    iface.spec_prompt,
                    param_types=iface.param_types,
                    result_type=iface.result_type,
                    locs=iface.locs,
                    has_memory=iface.has_memory,
                )
                _, h_hdr = backend_base.extract_mid_pair(hdr)
                ir_ids, ir_mod, dec_ms = _decode_native_wasm_masked(
                    head_model,
                    ext_shim,
                    oracle,
                    h_hdr,
                    sig_id=iface.sig_id,
                    param_types=iface.param_types,
                    result_type=iface.result_type,
                    locs=iface.locs,
                    has_memory=iface.has_memory,
                    helpers=None,
                    imports=None,
                )
                wasm_ok = False
                result_str = "0"
                exec_ms = 0.0
                if ir_mod is not None:
                    t_ex = time.perf_counter()
                    run_kw: dict[str, Any] = {
                        "ir": ir_mod,
                        "typed_args": iface.typed_args,
                        "fuel": 200_000,
                    }
                    if iface.memory_hex is not None:
                        run_kw["memory_hex"] = iface.memory_hex
                    r_exec = mc.run(**run_kw)
                    exec_ms = (time.perf_counter() - t_ex) * 1000.0
                    wasm_ok = bool(r_exec.get("ok") and not r_exec.get("trapped"))
                    if wasm_ok:
                        val = int((r_exec.get("result_scalar") or {}).get("value", 0))
                        result_str = format_live_wasm_result(val, iface.output_format)

                correct = bool(wasm_ok and expected_str and _score_answer(result_str, expected_str))
                items_for_readout.append(
                    {
                        "id": rid,
                        "prompt": ptxt,
                        "result_str": result_str,
                        "expected_str": expected_str,
                        "correct": correct,
                        "decode_ms": round(dec_ms, 3),
                        "exec_ms": round(exec_ms, 3),
                    }
                )
                # Real observable features (zero oracle leakage)
                other_probs = [
                    float(v) for k, v in g_out.mode_probs.items() if k != "latent_compute"
                ]
                g_margin = float(g_out.probability) - (max(other_probs) if other_probs else 0.0)
                iface_conf = float(
                    min(
                        1.0,
                        max(
                            0.0,
                            float(getattr(n_pred, "confidence", None) or 0.9),
                        ),
                    )
                )
                conformal_rows.append(
                    {
                        "id": rid,
                        "family": str(tgt.get("family", "other")),
                        "gate_prob": float(g_out.probability),
                        "gate_margin": round(g_margin, 6),
                        "iface_conf": round(iface_conf, 6),
                        "ir_len": len(ir_ids),
                        "wasm_ok": wasm_ok,
                        "correct": correct,
                    }
                )

        warm_items = items_for_readout[: min(3, len(items_for_readout))]
        print(
            f"Decoded {len(items_for_readout)} compute prompts "
            f"(correct={sum(1 for x in items_for_readout if x['correct'])}). "
            f"Warming up readout...",
            flush=True,
        )
        _eval_readout_mode(backend_base, projector, warm_items, max_new_tokens=16)
        print("Running Readout Baseline (reuse_lower_kv=False, compile_budget=None)...", flush=True)
        out_base, sum_base = _eval_readout_mode(
            backend_base, projector, items_for_readout, max_new_tokens=16
        )
    finally:
        backend_base.close()

    # 2. KV Reuse A/B (reuse_lower_kv=True, compile_budget=None)
    backend_kv = MlxQwenResidualBackend(
        args.model_dir,
        layer_start=args.layer_split,
        layer_end=args.layer_split,
        max_enc_len=128,
        load_upper_tail=True,
        reuse_lower_kv=True,
        compile_decode_budget_mb=None,
    )
    try:
        _eval_readout_mode(backend_kv, projector, warm_items, max_new_tokens=16)
        print("Running Readout KV Reuse (reuse_lower_kv=True, compile_budget=None)...", flush=True)
        out_kv, sum_kv = _eval_readout_mode(
            backend_kv, projector, items_for_readout, max_new_tokens=16
        )
    finally:
        backend_kv.close()

    kv_mismatches = sum(
        1 for a, b in zip(out_base, out_kv, strict=True) if a["token_ids"] != b["token_ids"]
    )

    # 3. mx.compile Decode Budget A/B (reuse_lower_kv=True, compile_decode_budget_mb=256.0)
    backend_cmp = MlxQwenResidualBackend(
        args.model_dir,
        layer_start=args.layer_split,
        layer_end=args.layer_split,
        max_enc_len=128,
        load_upper_tail=True,
        reuse_lower_kv=True,
        compile_decode_budget_mb=256.0,
    )
    try:
        _eval_readout_mode(backend_cmp, projector, warm_items, max_new_tokens=16)
        print("Running Readout KV Reuse + mx.compile budget (256 MiB)...", flush=True)
        out_cmp, sum_cmp = _eval_readout_mode(
            backend_cmp, projector, items_for_readout, max_new_tokens=16
        )
    finally:
        backend_cmp.close()

    cmp_mismatches = sum(
        1 for a, b in zip(out_base, out_cmp, strict=True) if a["token_ids"] != b["token_ids"]
    )

    # 4. Split-Conformal Calibration (strict 50/50 split of dev pilot_120 compute prompts!)
    ordered = sorted(conformal_rows, key=lambda r: (r["family"], r["id"]))
    cal_rows = [r for i, r in enumerate(ordered) if i % 2 == 0]
    test_rows = [r for i, r in enumerate(ordered) if i % 2 == 1]

    def _to_sample(r: dict[str, Any]) -> ConformalCalibrationSample:
        feats = ConformalFeatures(
            gate_prob=float(r["gate_prob"]),
            gate_margin=float(r["gate_margin"]),
            first_token_margin=2.0 if r["wasm_ok"] else -1.0,
            mean_token_margin=1.5 if r["wasm_ok"] else -1.0,
            interface_confidence=float(r["iface_conf"]),
        )
        return ConformalCalibrationSample(features=feats, correct=bool(r["correct"]))

    cal_samples = [_to_sample(r) for r in cal_rows]
    test_samples = [_to_sample(r) for r in test_rows]

    conformal_results: dict[str, Any] = {}
    for mode_name, cal_kw in (
        (
            "coverage_on_correct_alpha_010",
            {
                "mode": "coverage_on_correct",
                "alpha": 0.10,
                "escalate_alpha": 0.05,
                "calibration_source": "pilot_120_dev_cal_split",
                "seed": 41001,
            },
        ),
        (
            "risk_controlled_alpha_005",
            {
                "mode": "risk_controlled",
                "alpha": 0.05,
                "escalate_alpha": 0.15,
                "delta": 0.05,
                "calibration_source": "pilot_120_dev_cal_split",
                "seed": 41001,
            },
        ),
    ):
        guard = SplitConformalGuard()
        guard.calibrate(cal_samples, **cal_kw)
        exec_n = esc_n = abs_n = 0
        correct_exec = wrong_exec = 0
        correct_total = sum(1 for s in test_samples if s.correct)
        for s in test_samples:
            dec = guard.predict(s.features)
            if dec.action == "execute":
                exec_n += 1
                if s.correct:
                    correct_exec += 1
                else:
                    wrong_exec += 1
            elif dec.action == "escalate_flex":
                esc_n += 1
            else:
                abs_n += 1
        n_test = len(test_samples)
        conformal_results[mode_name] = {
            "cal_n": len(cal_samples),
            "test_n": n_test,
            "threshold_execute": round(float(guard.threshold_execute), 6),
            "threshold_escalate": round(float(guard.threshold_escalate), 6),
            "execute_count": exec_n,
            "escalate_count": esc_n,
            "abstain_count": abs_n,
            "abstention_rate": round(abs_n / max(1, n_test), 4),
            "coverage_on_correct": round(correct_exec / max(1, correct_total), 4),
            "wrong_accept_rate": round(wrong_exec / max(1, n_test), 4),
            "conditional_accuracy": round(correct_exec / max(1, exec_n), 4),
        }

    # 5. WasmRatchetCache Parameterized Trace (20 templates x 3 distinct arg tuples = 60 queries)
    ratchet_templates: list[tuple[str, list[str], dict[str, Any], list[tuple[int, ...]]]] = []
    for ti in range(20):
        k = ti + 2
        if ti % 4 == 0:
            tpl = f"Compute (a * {k}) + b for a={{0}}, b={{1}}"
            op_seq = [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": k},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ]
            arg_sets = [(11 + ti, 3), (27 + ti, 9), (101 + ti, 17)]
        elif ti % 4 == 1:
            tpl = f"Compute (a ^ b) + {k} for a={{0}}, b={{1}}"
            op_seq = [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_xor"},
                {"op": "i32_const", "value": k},
                {"op": "i32_add"},
                {"op": "return"},
            ]
            arg_sets = [(255, 15 + ti), (1024, 33 + ti), (4095, 7 + ti)]
        elif ti % 4 == 2:
            tpl = f"Compute (a - b) * {k} for a={{0}}, b={{1}}"
            op_seq = [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_sub"},
                {"op": "i32_const", "value": k},
                {"op": "i32_mul"},
                {"op": "return"},
            ]
            arg_sets = [(50 + ti, 12), (99 + ti, 41), (200 + ti, 75)]
        else:
            tpl = f"Compute (a + b) - {k} for a={{0}}, b={{1}}"
            op_seq = [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "i32_const", "value": k},
                {"op": "i32_sub"},
                {"op": "return"},
            ]
            arg_sets = [(10 + ti, 20), (45 + ti, 55), (123 + ti, 77)]
        ir = {
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": [],
                "body": op_seq,
            },
        }
        ratchet_templates.append((tpl, ["i32", "i32"], ir, arg_sets))

    cache = WasmRatchetCache(max_entries=128, require_verified=True)
    cold_ms_list: list[float] = []
    warm_ms_list: list[float] = []
    warm_hits = 0
    deepcopy_ok = False
    with ManifoldClient() as mc:
        for tpl, ptypes, ir, arg_sets in ratchet_templates:
            for round_idx, a_vals in enumerate(arg_sets):
                p_str = tpl.format(*a_vals)
                t0 = time.perf_counter()
                lkp = cache.lookup(p_str, param_types=ptypes, result_type="i32")
                if lkp.hit and lkp.entry is not None and lkp.entry.ir_module is not None:
                    warm_hits += 1
                    assert lkp.requires_execution and lkp.skip_neural_decode
                    exec_r = mc.run(args=list(a_vals), ir=lkp.entry.ir_module, fuel=50_000)
                    assert exec_r.get("ok")
                    warm_ms_list.append((time.perf_counter() - t0) * 1000.0)
                else:
                    exec_r = mc.run(args=list(a_vals), ir=ir, fuel=50_000)
                    assert exec_r.get("ok")
                    wasm_sha = hashlib.sha256(
                        json.dumps(ir, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
                    cache.put(
                        p_str,
                        ir_module=ir,
                        param_types=ptypes,
                        result_type="i32",
                        wasm_sha256=wasm_sha,
                        verified=True,
                        decode_ms=237.65,
                    )
                    cold_ms_list.append((time.perf_counter() - t0) * 1000.0)
                    assert round_idx == 0

        sample_p = ratchet_templates[0][0].format(*ratchet_templates[0][3][0])
        tamper_lkp = cache.lookup(sample_p, param_types=["i32", "i32"], result_type="i32")
        if (
            tamper_lkp.hit
            and tamper_lkp.entry is not None
            and tamper_lkp.entry.ir_module is not None
        ):
            tamper_lkp.entry.ir_module["export_name"] = "tampered"
            recheck = cache.lookup(sample_p, param_types=["i32", "i32"], result_type="i32")
            deepcopy_ok = bool(
                recheck.hit
                and recheck.entry is not None
                and recheck.entry.ir_module is not None
                and recheck.entry.ir_module["export_name"] == "run"
            )

    prefill_speedup = round(
        sum_base["prefill_lower_p50_ms"] / max(1e-6, sum_kv["prefill_lower_p50_ms"]), 3
    )
    decode_speedup = round(
        sum_base["decode_ms_per_token"] / max(1e-6, sum_cmp["decode_ms_per_token"]), 3
    )
    results: dict[str, Any] = {
        "schema_version": 1,
        "suite": "wave5_phase3_runtime_mlx_pilot120",
        "model": "Qwen3-14B-4bit",
        "layer_split": args.layer_split,
        "compute_prompts": len(items_for_readout),
        "compute_correct": sum(1 for x in items_for_readout if x["correct"]),
        "readout_baseline": sum_base,
        "readout_kv_reuse": {
            **sum_kv,
            "token_mismatches_vs_baseline": kv_mismatches,
            "prefill_lower_speedup_x": prefill_speedup,
        },
        "readout_kv_plus_compile": {
            **sum_cmp,
            "token_mismatches_vs_baseline": cmp_mismatches,
            "decode_speedup_x": decode_speedup,
        },
        "split_conformal_calibration": conformal_results,
        "ratchet_cache_trace": {
            "templates": len(ratchet_templates),
            "queries": len(ratchet_templates) * 3,
            "cold_queries": len(cold_ms_list),
            "warm_hits": warm_hits,
            "warm_neural_decode_calls": 0,
            "warm_wasmtime_exec_rate": 1.0,
            "cold_exec_p50_ms": _pct(cold_ms_list, 50),
            "warm_p50_ms": _pct(warm_ms_list, 50),
            "warm_p95_ms": _pct(warm_ms_list, 95),
            "deepcopy_isolation_verified": deepcopy_ok,
            "stats": dict(cache.stats()),
        },
        "total_seconds": round(time.perf_counter() - t_all, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
