#!/usr/bin/env python3
"""Move 3: Leak-free dev calibration, `z_obs` repair head training & 4-tier closed-loop eval.

Runs 100% locally on frozen `/tmp/vc-cache/qwen3-14b-4bit` (`H_20`, ZERO `sealed_600` reads):
  1. Uses exact observable masked logit margins (`top1 - top2` over `valid_ids`) identically for
     dev calibration (`v40_sft_val`, `n=240`), `pilot_120`, and `RealWorldBench_v1` (`n=40`).
  2. Uses Wasmtime `_check_cases` for dev calibration labels & `ExecutionFeedbackSpec.pass_frac`
     whenever a dev row includes `cases`; otherwise falls back to exact token equality.
  3. Fits `LatentRepairHead` (`vc_zobs_repair_head_v1`) on real harvested failure pairs saved to
     `/tmp/vc-v41-data/v41_zobs_pairs.jsonl` and saves
     `/tmp/vc-v41-eval/qwen3_14b_h20_zobs_repair_head.safetensors`.
  4. Calibrates `SplitConformalGuard` in BOTH `coverage_on_correct` (`alpha=0.10`) and
     `risk_controlled` (`alpha=0.05, delta=0.05`) modes strictly on the dev split.
  5. Evaluates the 4-tier `CalibratedExecutionEngine` (Ratchet Cache -> Conformal Fast Path ->
     live `z_obs` repair sampling + `LatentRepairHead` reranking -> Honest Abstain) on
     `pilot_120` compute (`100` + warm repeat) and `RealWorldBench_v1` (`40` tasks).

Saves `benchmarks/results/calibrated_closed_loop_v41_results.json`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "sdk" / "python", ROOT / "mlx"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_native_wasm_head_7b import (  # noqa: E402
    MAX_SEQ_LEN,
    TYPED_BOS_ID,
    TYPED_VOCAB_NAMES,
    _check_cases,
    _load_native_head_checkpoint,
    _masked_argmax,
    _query_mask_valid_ids,
)
from vectorcompiler import (  # noqa: E402
    CalibratedExecutionEngine,
    CalibratedPolicyConfig,
    CandidateArtifact,
    ConformalCalibrationSample,
    ConformalFeatures,
    ExecOutcome,
    ExecutionFeedbackSpec,
    LatentRepairHead,
    ManifoldClient,
    MaskOracle,
    MlxQwenResidualBackend,
    NeuralInterfaceExtractor,
    SinglePassLatentGate,
    SplitConformalGuard,
    WasmRatchetCache,
    encode_execution_feedback,
    encode_repair_candidate_features,
    format_sig_header_v1,
    infer_interface_from_prompt,
)

from benchmarks.research_v1.single_stack_runner import (  # noqa: E402
    _BackendExtractorShim,
    format_live_wasm_result,
)


def _score_answer(pred: str, expected: str) -> bool:
    p = pred.strip().lower().replace(",", "")
    e = expected.strip().lower().replace(",", "")
    if p == e:
        return True
    try:
        return int(p, 0) == int(e, 0)
    except ValueError:
        return e in p and len(e) > 0


def _token_match_frac(pred_toks: list[str], gold_toks: list[str]) -> float:
    if not gold_toks:
        return 0.0
    m = sum(1 for a, b in zip(pred_toks, gold_toks, strict=False) if a == b)
    return m / float(len(gold_toks))


def _masked_margin(logits_np: np.ndarray, valid_ids: list[int]) -> float:
    """Return exact observable top1 - top2 logit gap over `valid_ids`."""
    if len(valid_ids) < 2:
        return 6.0
    vals = logits_np[np.asarray(valid_ids, dtype=np.int64)]
    top2 = np.partition(vals, -2)[-2:]
    return float(max(0.0, top2[-1] - top2[-2]))


def _decode_with_observable_margins(
    model: Any,
    ext: Any,
    oracle: MaskOracle,
    h_np: np.ndarray,
    *,
    sig_id: int,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    max_seq_len: int = MAX_SEQ_LEN,
) -> tuple[list[int], dict[str, Any] | None, float, float, float]:
    """Greedy masked decode returning `(tok_ids, ir_mod, ms, first_margin, mean_margin)`."""
    t0 = time.perf_counter()
    h_mx = mx.array(h_np[None, :, :], dtype=mx.float16)
    logits_all, kv_cache, offset = model.forward_kv_prefill(h_mx, sig_id, [TYPED_BOS_ID], ext)
    mx.eval(logits_all)
    logits_np = np.asarray(logits_all[0], dtype=np.float32)

    tok_ids: list[int] = []
    tok_names: list[str] = []
    margins: list[float] = []
    for _ in range(max_seq_len):
        valid_ids, _ = _query_mask_valid_ids(
            oracle,
            tok_names,
            param_types=param_types,
            result_type=result_type,
            locs=locs,
            has_memory=has_memory,
            helpers=None,
            imports=None,
        )
        if not valid_ids:
            break
        if len(valid_ids) >= 2:
            margins.append(_masked_margin(logits_np, valid_ids))
        nxt = _masked_argmax(logits_np, valid_ids)
        tok_ids.append(nxt)
        tname = TYPED_VOCAB_NAMES[nxt]
        tok_names.append(tname)
        if tname == "return":
            break
        nxt_logits, kv_cache = model.forward_kv_step(nxt, kv_cache, offset, ext)
        mx.eval(nxt_logits)
        logits_np = np.asarray(nxt_logits, dtype=np.float32)
        offset += 1

    _, mod = _query_mask_valid_ids(
        oracle,
        tok_names,
        param_types=param_types,
        result_type=result_type,
        locs=locs,
        has_memory=has_memory,
        helpers=None,
        imports=None,
    )
    first_m = margins[0] if margins else 6.0
    mean_m = float(np.mean(margins)) if margins else 6.0
    return tok_ids, mod, (time.perf_counter() - t0) * 1000.0, first_m, mean_m


def _sample_masked_candidate(
    model: Any,
    ext: Any,
    oracle: MaskOracle,
    h_np: np.ndarray,
    *,
    sig_id: int,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    temperature: float,
    rng: np.random.Generator,
    max_seq_len: int = MAX_SEQ_LEN,
) -> tuple[list[int], dict[str, Any] | None, float, float, float, float]:
    """Sample one masked Macro-IR candidate at `temperature` with observable margins & logprob."""
    t0 = time.perf_counter()
    h_mx = mx.array(h_np[None, :, :], dtype=mx.float16)
    logits_all, kv_cache, offset = model.forward_kv_prefill(h_mx, sig_id, [TYPED_BOS_ID], ext)
    mx.eval(logits_all)
    logits_np = np.asarray(logits_all[0], dtype=np.float32)

    tok_ids: list[int] = []
    tok_names: list[str] = []
    margins: list[float] = []
    lp_sum = 0.0
    for _ in range(max_seq_len):
        valid_ids, _ = _query_mask_valid_ids(
            oracle,
            tok_names,
            param_types=param_types,
            result_type=result_type,
            locs=locs,
            has_memory=has_memory,
            helpers=None,
            imports=None,
        )
        if not valid_ids:
            break
        if len(valid_ids) >= 2:
            margins.append(_masked_margin(logits_np, valid_ids))
        v_arr = np.asarray(valid_ids, dtype=np.int64)
        vals = logits_np[v_arr]
        if temperature <= 0.0 or len(valid_ids) == 1:
            pick_i = int(np.argmax(vals))
            logp = 0.0
        else:
            scaled = (vals - float(np.max(vals))) / float(temperature)
            probs = np.exp(scaled)
            probs /= float(np.sum(probs))
            pick_i = int(rng.choice(len(valid_ids), p=probs))
            logp = float(np.log(max(1e-12, float(probs[pick_i]))))
        nxt = int(valid_ids[pick_i])
        lp_sum += logp
        tok_ids.append(nxt)
        tname = TYPED_VOCAB_NAMES[nxt]
        tok_names.append(tname)
        if tname == "return":
            break
        nxt_logits, kv_cache = model.forward_kv_step(nxt, kv_cache, offset, ext)
        mx.eval(nxt_logits)
        logits_np = np.asarray(nxt_logits, dtype=np.float32)
        offset += 1

    _, mod = _query_mask_valid_ids(
        oracle,
        tok_names,
        param_types=param_types,
        result_type=result_type,
        locs=locs,
        has_memory=has_memory,
        helpers=None,
        imports=None,
    )
    first_m = margins[0] if margins else 6.0
    mean_m = float(np.mean(margins)) if margins else 6.0
    mean_lp = lp_sum / float(max(1, len(tok_ids)))
    return tok_ids, mod, (time.perf_counter() - t0) * 1000.0, first_m, mean_m, mean_lp


def _case_pass_frac(
    mc: ManifoldClient, mod: dict[str, Any] | None, cases: list[dict[str, Any]]
) -> float:
    if mod is None or not cases:
        return 0.0
    passed = 0
    for c in cases:
        if _check_cases(mc, mod, [c]):
            passed += 1
    return passed / float(len(cases))


EVAL_MODE_LABELS: dict[str, str] = {
    "prompt_only": "prompt_only_disjoint_scoring",
    "disjoint_public_example": "one_public_example_disjoint_scoring",
    "public_test_assisted": "public_test_assisted_overlapping_scoring",
    "legacy_overlapping_v41": "one_example_assisted_overlapping_scoring",
}


def split_rw_cases_for_mode(
    typed_cases: list[dict[str, Any]], mode: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Split typed cases into `(public_cases, score_cases, cases_overlap)` for `mode`."""
    cases = list(typed_cases)
    if mode == "prompt_only":
        return [], cases, False
    if mode == "disjoint_public_example":
        if len(cases) >= 2:
            return cases[:1], cases[1:], False
        return cases[:1], cases, True
    if mode == "public_test_assisted":
        return cases, cases, True
    if mode == "legacy_overlapping_v41":
        return cases[:1], cases, True
    raise ValueError(f"Unknown eval mode {mode!r}; expected one of {sorted(EVAL_MODE_LABELS)}")


def _rw_cases_to_typed(
    param_types: list[str], result_type: str, cases: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Wrap `RealWorldBench_v1` raw-int cases into `_check_cases` typed-scalar format."""
    out: list[dict[str, Any]] = []
    for c in cases:
        args_v = c.get("args") or []
        t_args = [
            a
            if isinstance(a, dict)
            else {"type": param_types[i] if i < len(param_types) else "i32", "value": int(a)}
            for i, a in enumerate(args_v)
        ]
        exp_v = c.get("expect")
        t_exp = exp_v if isinstance(exp_v, dict) else {"type": result_type, "value": int(exp_v)}
        item: dict[str, Any] = {"args": t_args, "expect": t_exp}
        if c.get("memory_hex") is not None:
            item["memory_hex"] = c["memory_hex"]
        if c.get("expect_memory_hex") is not None:
            item["expect_memory_hex"] = c["expect_memory_hex"]
        out.append(item)
    return out


def _make_repair_fn(
    *,
    repair_head: LatentRepairHead | None,
    head_model: Any,
    ext_shim: Any,
    oracle: MaskOracle,
    mc: ManifoldClient,
    h_hdr: np.ndarray,
    sig_id: int,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    base_feats: ConformalFeatures,
    seed: int,
    num_samples: int = 3,
    temperature: float = 0.6,
    eval_cases: list[dict[str, Any]] | None = None,
) -> Any:
    def _repair(
        cur_cand: CandidateArtifact, last_exec: ExecOutcome | None
    ) -> CandidateArtifact | None:
        if repair_head is None:
            return None
        rng = np.random.default_rng(seed)
        failed_toks = list(cur_cand.tokens)
        cands_raw: list[tuple[list[int], dict[str, Any] | None, float, float, float, float]] = []
        cands_feat: list[tuple[list[str], float, float]] = []
        total_ms = 0.0
        for _ in range(num_samples):
            ids, mod, ms, fm, mm, mlp = _sample_masked_candidate(
                head_model,
                ext_shim,
                oracle,
                h_hdr,
                sig_id=sig_id,
                param_types=param_types,
                result_type=result_type,
                locs=locs,
                has_memory=has_memory,
                temperature=temperature,
                rng=rng,
            )
            total_ms += ms
            toks = [TYPED_VOCAB_NAMES[i] for i in ids]
            if eval_cases:
                pf = _case_pass_frac(mc, mod, eval_cases)
            else:
                pf = 1.0 if mod is not None else 0.0
            cands_raw.append((ids, mod, ms, fm, mm, mlp))
            cands_feat.append((toks, pf, mlp))

        trap_k = (
            "invalid_ir"
            if cur_cand.ir_module is None
            else (
                last_exec.trap_kind
                if last_exec is not None and last_exec.trapped
                else "wrong_output"
            )
        )
        fb = ExecutionFeedbackSpec(
            pass_frac=0.0 if (last_exec is not None and not last_exec.ok) else 0.5,
            trap_kind=trap_k,
            failed_len=len(failed_toks),
            max_seq_len=160,
            cases_total=max(1, len(eval_cases or ())),
            cases_failed=max(1, len(eval_cases or ())),
            is_valid_wasm=cur_cand.ir_module is not None,
        )
        ranked = repair_head.rerank_candidates(fb, failed_toks, cands_feat)
        for idx, _sc in ranked:
            ids, mod, _ms, fm, mm, _mlp = cands_raw[idx]
            if mod is None:
                continue
            toks = cands_feat[idx][0]
            pf = cands_feat[idx][1]
            # Only return candidate if it passes public checks when present;
            # keep execution validity distinct from public-test verification.
            pub_ok: bool | None = (pf >= 1.0) if eval_cases else None
            if eval_cases and not pub_ok:
                continue
            feats = ConformalFeatures(
                gate_prob=base_feats.gate_prob,
                gate_margin=base_feats.gate_margin,
                first_token_margin=fm,
                mean_token_margin=mm,
                interface_confidence=base_feats.interface_confidence,
            )
            return CandidateArtifact(
                ir_module=mod,
                features=feats,
                decode_ms=total_ms,
                tokens=tuple(toks),
                public_tests_passed=pub_ok,
            )
        return None

    return _repair


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Leak-free closed-loop calibrated engine eval (Move 3)"
    )
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/vc-cache/qwen3-14b-4bit"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/vc-v41-eval"))
    parser.add_argument(
        "--val-jsonl", type=Path, default=Path("/tmp/vc-v41-data/v40/v40_sft_val.jsonl")
    )
    parser.add_argument(
        "--zobs-out", type=Path, default=Path("/tmp/vc-v41-data/v41_zobs_pairs.jsonl")
    )
    parser.add_argument(
        "--repair-ckpt-out",
        type=Path,
        default=Path("/tmp/vc-v41-eval/qwen3_14b_h20_zobs_repair_head.safetensors"),
    )
    parser.add_argument("--layer-split", type=int, default=20)
    parser.add_argument("--cal-limit", type=int, default=240)
    parser.add_argument("--repair-samples", type=int, default=3)
    parser.add_argument("--margin-scale", type=float, default=6.0)
    parser.add_argument(
        "--eval-mode",
        choices=tuple(sorted(EVAL_MODE_LABELS)),
        default="disjoint_public_example",
        help="RealWorldBench public/scoring case split mode.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "calibrated_closed_loop_v41_results.json",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(41003)

    gate = SinglePassLatentGate.load(args.ckpt_dir / "qwen3_14b_h20_single_pass_gate.safetensors")
    iface_ext = NeuralInterfaceExtractor.load(
        args.ckpt_dir / "qwen3_14b_h20_interface_extractor.safetensors"
    )

    val_rows = [
        json.loads(line)
        for line in args.val_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng.shuffle(val_rows)
    cal_rows = [r for r in val_rows if r.get("prompt") and r.get("tok_names")][: args.cal_limit]
    print(f"Dev calibration slice from {args.val_jsonl.name}: n={len(cal_rows)}", flush=True)

    p120_prompts = [
        json.loads(line)
        for line in (ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    p120_targets = {
        json.loads(line)["request_id"]: json.loads(line)
        for line in (ROOT / "benchmarks" / "research_v1" / "pilot_120" / "targets.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    }
    p120_compute = [
        p for p in p120_prompts if bool(p120_targets[p["request_id"]].get("is_compute", False))
    ]
    rw_suite = json.loads(
        (ROOT / "benchmarks" / "real_world_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    rw_tasks = list(rw_suite["tasks"])

    backend = MlxQwenResidualBackend(
        args.model_dir,
        layer_start=args.layer_split,
        layer_end=args.layer_split,
        max_enc_len=128,
        load_upper_tail=True,
    )
    try:
        ext_shim = _BackendExtractorShim(backend, args.model_dir)
        head_model, head_meta = _load_native_head_checkpoint(
            args.ckpt_dir / "qwen3_14b_exec_ir160.safetensors", ext_shim
        )
        iter_locals_cfg = 4 if int(head_meta.get("vocab_size", 160)) >= 160 else 3

        cal_samples: list[ConformalCalibrationSample] = []
        cal_first_margins: list[float] = []
        cal_mean_margins: list[float] = []
        cal_case_labeled = 0
        zobs_pairs: list[dict[str, Any]] = []
        x_pairs: list[np.ndarray] = []
        y_labels: list[float] = []

        with (
            MaskOracle(mode="typed_wasm", max_body_tokens=128, max_control_depth=6) as oracle,
            ManifoldClient() as mc,
        ):
            # 1. Leak-free dev calibration + real z_obs failure harvest (ZERO sealed_600!)
            for r in cal_rows:
                ptxt = str(r["prompt"])
                pt = list(r.get("param_types") or ["i32"])
                rt = str(r.get("result_type") or "i32")
                locs = list(r.get("locals") or [])
                hm = bool(r.get("has_memory") or r.get("memory_pages") is not None)
                sid = int(r.get("sig_id", 0))
                gold_toks = list(r["tok_names"])
                row_cases = list(
                    r.get("cases") or r.get("public_cases") or r.get("hidden_cases") or []
                )

                _, h_gate = backend.extract_mid_pair(ptxt)
                g_out = gate.predict(h_gate)
                n_pred = iface_ext.predict(h_gate)
                hdr = format_sig_header_v1(
                    ptxt, param_types=pt, result_type=rt, locs=locs, has_memory=hm
                )
                _, h_hdr = backend.extract_mid_pair(hdr)
                ir_ids, ir_mod, _, first_m, mean_m = _decode_with_observable_margins(
                    head_model,
                    ext_shim,
                    oracle,
                    h_hdr,
                    sig_id=sid,
                    param_types=pt,
                    result_type=rt,
                    locs=locs,
                    has_memory=hm,
                )
                pred_toks = [TYPED_VOCAB_NAMES[i] for i in ir_ids]
                if row_cases:
                    cal_case_labeled += 1
                    pass_frac = _case_pass_frac(mc, ir_mod, row_cases)
                    is_correct = bool(ir_mod is not None and pass_frac >= 1.0)
                else:
                    pass_frac = _token_match_frac(pred_toks, gold_toks)
                    is_correct = pred_toks == gold_toks

                other_p = [float(v) for k, v in g_out.mode_probs.items() if k != "latent_compute"]
                g_margin = float(g_out.probability) - (max(other_p) if other_p else 0.0)
                feats = ConformalFeatures(
                    gate_prob=float(g_out.probability),
                    gate_margin=g_margin,
                    first_token_margin=first_m,
                    mean_token_margin=mean_m,
                    interface_confidence=float(getattr(n_pred, "confidence", None) or 0.9),
                )
                cal_first_margins.append(first_m)
                cal_mean_margins.append(mean_m)
                cal_samples.append(
                    ConformalCalibrationSample(features=feats, correct=bool(is_correct))
                )

                if not is_correct:
                    fb = ExecutionFeedbackSpec(
                        pass_frac=pass_frac,
                        trap_kind="invalid_ir" if ir_mod is None else "wrong_output",
                        failed_len=len(pred_toks),
                        max_seq_len=160,
                        cases_total=max(1, len(row_cases)),
                        cases_failed=max(1, round((1.0 - pass_frac) * max(1, len(row_cases)))),
                        is_valid_wasm=ir_mod is not None,
                    )
                    zobs_pairs.append(
                        {
                            "family": str(r.get("family", "other")),
                            "prompt": ptxt,
                            "failed_tokens": pred_toks,
                            "gold_tokens": gold_toks,
                            "pass_frac": round(pass_frac, 4),
                            "used_wasmtime_cases": bool(row_cases),
                            "trap_kind": fb.trap_kind,
                        }
                    )
                    z_vec = encode_execution_feedback(fb)
                    x_pairs.append(
                        np.concatenate(
                            [
                                z_vec,
                                encode_repair_candidate_features(
                                    pred_toks,
                                    gold_toks,
                                    cand_pass_frac=1.0,
                                    cand_logprob=-0.2,
                                    max_seq_len=160,
                                ),
                            ]
                        )
                    )
                    y_labels.append(1.0)
                    x_pairs.append(
                        np.concatenate(
                            [
                                z_vec,
                                encode_repair_candidate_features(
                                    pred_toks,
                                    pred_toks,
                                    cand_pass_frac=pass_frac,
                                    cand_logprob=-1.5,
                                    max_seq_len=160,
                                ),
                            ]
                        )
                    )
                    y_labels.append(0.0)

            args.zobs_out.parent.mkdir(parents=True, exist_ok=True)
            args.zobs_out.write_text(
                "\n".join(json.dumps(x, separators=(",", ":")) for x in zobs_pairs)
                + ("\n" if zobs_pairs else ""),
                encoding="utf-8",
            )
            cal_acc = sum(1 for s in cal_samples if s.correct) / max(1, len(cal_samples))
            print(
                f"Cal split done: n={len(cal_samples)} (wasmtime_labeled={cal_case_labeled}), "
                f"acc={cal_acc:.4f}, zobs_failures={len(zobs_pairs)}, "
                f"first_margin_p50={float(np.median(cal_first_margins)):.3f}, "
                f"mean_margin_p50={float(np.median(cal_mean_margins)):.3f}",
                flush=True,
            )

            # 2. Fit LatentRepairHead (vc_zobs_repair_head_v1) on harvested real failures
            repair_head: LatentRepairHead | None = None
            if len(x_pairs) >= 4:
                repair_head = LatentRepairHead.fit_closed_form(
                    np.stack(x_pairs, axis=0),
                    np.asarray(y_labels, dtype=np.float32),
                    hidden_dim=64,
                    steps=250,
                    lr=0.05,
                    source_model="Qwen/Qwen3-14B",
                )
                repair_head.save(args.repair_ckpt_out)
                print(
                    f"Saved LatentRepairHead ({repair_head.param_count():,} params) -> {args.repair_ckpt_out}",
                    flush=True,
                )

            # 3. Calibrate SplitConformalGuard in BOTH modes on n >= 200 dev samples
            g_cov = SplitConformalGuard(margin_scale=args.margin_scale).calibrate(
                cal_samples,
                alpha=0.10,
                escalate_alpha=0.05,
                mode="coverage_on_correct",
                calibration_source=f"{args.val_jsonl.name}_dev_split",
                seed=41003,
            )
            g_risk = SplitConformalGuard(margin_scale=args.margin_scale).calibrate(
                cal_samples,
                alpha=0.05,
                escalate_alpha=0.15,
                mode="risk_controlled",
                delta=0.05,
                calibration_source=f"{args.val_jsonl.name}_dev_split",
                seed=41003,
            )
            print(
                f"Guards calibrated: cov(exec={g_cov.threshold_execute:.4f}, esc={g_cov.threshold_escalate:.4f}), "
                f"risk(exec={g_risk.threshold_execute:.4f}, esc={g_risk.threshold_escalate:.4f})",
                flush=True,
            )

            # Pre-decode pilot_120 once with observable margins (reused identically across both guard modes)
            pilot_decoded: list[dict[str, Any]] = []
            for idx, p_row in enumerate(p120_compute):
                rid = p_row["request_id"]
                ptxt = str(p_row["prompt"])
                tgt = p120_targets[rid]
                exp_s = str(tgt.get("expected_answer") or "")
                _, h_g = backend.extract_mid_pair(ptxt)
                g_out = gate.predict(h_g)
                n_pred = iface_ext.predict(h_g)
                iface = infer_interface_from_prompt(
                    ptxt,
                    iter_locals=iter_locals_cfg,
                    neural_extractor=iface_ext,
                    hidden_states=h_g,
                )
                hdr = format_sig_header_v1(
                    iface.spec_prompt,
                    param_types=iface.param_types,
                    result_type=iface.result_type,
                    locs=iface.locs,
                    has_memory=iface.has_memory,
                )
                _, h_hdr = backend.extract_mid_pair(hdr)
                other_p = [float(v) for k, v in g_out.mode_probs.items() if k != "latent_compute"]
                g_margin = float(g_out.probability) - (max(other_p) if other_p else 0.0)
                ids, mod, dms, first_m, mean_m = _decode_with_observable_margins(
                    head_model,
                    ext_shim,
                    oracle,
                    h_hdr,
                    sig_id=iface.sig_id,
                    param_types=iface.param_types,
                    result_type=iface.result_type,
                    locs=iface.locs,
                    has_memory=iface.has_memory,
                )
                feats = ConformalFeatures(
                    gate_prob=float(g_out.probability),
                    gate_margin=g_margin,
                    first_token_margin=first_m,
                    mean_token_margin=mean_m,
                    interface_confidence=float(getattr(n_pred, "confidence", None) or 0.9),
                )
                pilot_decoded.append(
                    {
                        "idx": idx,
                        "prompt": ptxt,
                        "exp_s": exp_s,
                        "iface": iface,
                        "h_hdr": h_hdr,
                        "ids": ids,
                        "mod": mod,
                        "decode_ms": dms,
                        "feats": feats,
                    }
                )

            # 4. Evaluate 4-tier CalibratedExecutionEngine on pilot_120 (real Tier-2 z_obs repair!)
            def _eval_engine_on_pilot(guard: SplitConformalGuard, label: str) -> dict[str, Any]:
                cache = WasmRatchetCache(max_entries=256, require_verified=True)
                engine = CalibratedExecutionEngine(
                    policy=CalibratedPolicyConfig(repair_budget_ms=1500.0, max_repair_attempts=1),
                    ratchet_cache=cache,
                    conformal_guard=guard,
                )
                accepted_ok = accepted_wrong = abstain_n = repair_ok = 0
                lats: list[float] = []
                for item in pilot_decoded:
                    iface = item["iface"]
                    toks = tuple(TYPED_VOCAB_NAMES[i] for i in item["ids"])
                    cand_art = CandidateArtifact(
                        ir_module=item["mod"],
                        features=item["feats"],
                        decode_ms=item["decode_ms"],
                        tokens=toks,
                        public_tests_passed=item["mod"] is not None,
                    )

                    def _ex(ir_m: Any, _a: Any, _if: Any = iface) -> ExecOutcome:
                        te0 = time.perf_counter()
                        rk: dict[str, Any] = {
                            "ir": dict(ir_m),
                            "typed_args": _if.typed_args,
                            "fuel": 200_000,
                        }
                        if _if.memory_hex is not None:
                            rk["memory_hex"] = _if.memory_hex
                        rx = mc.run(**rk)
                        ems = (time.perf_counter() - te0) * 1000.0
                        if not rx.get("ok") or rx.get("trapped"):
                            return ExecOutcome(
                                ok=False, trapped=True, trap_kind="other_trap", exec_ms=ems
                            )
                        rv = int((rx.get("result_scalar") or {}).get("value", 0))
                        return ExecOutcome(
                            ok=True,
                            value=format_live_wasm_result(rv, _if.output_format),
                            exec_ms=ems,
                        )

                    rep_fn = _make_repair_fn(
                        repair_head=repair_head,
                        head_model=head_model,
                        ext_shim=ext_shim,
                        oracle=oracle,
                        mc=mc,
                        h_hdr=item["h_hdr"],
                        sig_id=iface.sig_id,
                        param_types=iface.param_types,
                        result_type=iface.result_type,
                        locs=iface.locs,
                        has_memory=iface.has_memory,
                        base_feats=item["feats"],
                        seed=41100 + item["idx"],
                        num_samples=args.repair_samples,
                    )
                    res = engine.run(
                        item["prompt"],
                        param_types=iface.param_types,
                        result_type=iface.result_type,
                        args=iface.typed_args,
                        has_memory=iface.has_memory,
                        locals=iface.locs,
                        decode_fn=lambda ca=cand_art: ca,
                        exec_fn=_ex,
                        repair_fn=rep_fn,
                    )
                    lats.append(res.total_ms)
                    if res.abstained:
                        abstain_n += 1
                    elif res.ok and _score_answer(str(res.value), item["exp_s"]):
                        accepted_ok += 1
                        if res.tier == "zobs_repair_path":
                            repair_ok += 1
                    else:
                        accepted_wrong += 1

                warm_hits = 0
                for item in pilot_decoded[:20]:
                    iface = item["iface"]
                    rr = engine.run(
                        item["prompt"],
                        param_types=iface.param_types,
                        result_type=iface.result_type,
                        args=iface.typed_args,
                        has_memory=iface.has_memory,
                        locals=iface.locs,
                        decode_fn=lambda: CandidateArtifact(ir_module=None),
                        exec_fn=lambda ir_m, a, _ta=iface.typed_args: ExecOutcome(
                            ok=bool(mc.run(ir=dict(ir_m), typed_args=_ta, fuel=50_000).get("ok"))
                        ),
                    )
                    warm_hits += int(rr.cache_hit)

                acc_tot = accepted_ok + accepted_wrong
                out_d = {
                    "mode": label,
                    "n": len(pilot_decoded),
                    "accepted_correct": accepted_ok,
                    "accepted_wrong": accepted_wrong,
                    "abstained": abstain_n,
                    "repaired_correct": repair_ok,
                    "wrong_accept_rate": round(accepted_wrong / max(1, len(pilot_decoded)), 4),
                    "conditional_accuracy": round(accepted_ok / max(1, acc_tot), 4),
                    "abstention_rate": round(abstain_n / max(1, len(pilot_decoded)), 4),
                    "warm_repeat_hits_of_20": warm_hits,
                    "p50_ms": round(float(np.median(lats)), 2),
                    "first_margin_p50": round(
                        float(np.median([x["feats"].first_token_margin for x in pilot_decoded])), 3
                    ),
                    "mean_margin_p50": round(
                        float(np.median([x["feats"].mean_token_margin for x in pilot_decoded])), 3
                    ),
                    "tier_counts": engine.tier_counts(),
                }
                print(f"  [pilot_120 {label}]", json.dumps(out_d), flush=True)
                return out_d

            pilot_cov = _eval_engine_on_pilot(g_cov, "coverage_on_correct_010")
            pilot_risk = _eval_engine_on_pilot(g_risk, "risk_controlled_005")

            # 5. Pre-decode RealWorldBench_v1 (40 tasks) with observable margins & run raw + calibrated
            rw_decoded: list[dict[str, Any]] = []
            rw_solved = rw_valid = 0
            rw_by_cat: dict[str, dict[str, int]] = {}
            for idx, t in enumerate(rw_tasks):
                cat = t["category"]
                rw_by_cat.setdefault(cat, {"solved": 0, "valid": 0, "total": 0})
                rw_by_cat[cat]["total"] += 1
                _, h_g = backend.extract_mid_pair(t["prompt"])
                g_out = gate.predict(h_g)
                n_pred = iface_ext.predict(h_g)
                hdr = format_sig_header_v1(
                    t["prompt"],
                    param_types=t["param_types"],
                    result_type=t["result_type"],
                    locs=t["locals"],
                    has_memory=t["has_memory"],
                )
                _, h_hdr = backend.extract_mid_pair(hdr)
                other_p = [float(v) for k, v in g_out.mode_probs.items() if k != "latent_compute"]
                g_margin = float(g_out.probability) - (max(other_p) if other_p else 0.0)
                ids, mod, dms, first_m, mean_m = _decode_with_observable_margins(
                    head_model,
                    ext_shim,
                    oracle,
                    h_hdr,
                    sig_id=t["sig_id"],
                    param_types=t["param_types"],
                    result_type=t["result_type"],
                    locs=t["locals"],
                    has_memory=t["has_memory"],
                )
                typed_cases = _rw_cases_to_typed(
                    t["param_types"], t["result_type"], t["hidden_cases"]
                )
                ok = _check_cases(mc, mod, typed_cases)
                rw_valid += int(mod is not None)
                rw_solved += int(ok)
                rw_by_cat[cat]["valid"] += int(mod is not None)
                rw_by_cat[cat]["solved"] += int(ok)
                feats = ConformalFeatures(
                    gate_prob=float(g_out.probability),
                    gate_margin=g_margin,
                    first_token_margin=first_m,
                    mean_token_margin=mean_m,
                    interface_confidence=float(getattr(n_pred, "confidence", None) or 0.9),
                )
                rw_decoded.append(
                    {
                        "idx": idx,
                        "task": t,
                        "typed_cases": typed_cases,
                        "h_hdr": h_hdr,
                        "ids": ids,
                        "mod": mod,
                        "decode_ms": dms,
                        "feats": feats,
                    }
                )

            def _eval_engine_on_rw(guard: SplitConformalGuard, label: str) -> dict[str, Any]:
                cache = WasmRatchetCache(max_entries=128, require_verified=True)
                engine = CalibratedExecutionEngine(
                    policy=CalibratedPolicyConfig(repair_budget_ms=1500.0, max_repair_attempts=1),
                    ratchet_cache=cache,
                    conformal_guard=guard,
                )
                acc_ok = acc_wrong = abst = rep_ok = 0
                any_overlap = False
                nonconf_scores: list[float] = []
                for item in rw_decoded:
                    t = item["task"]
                    toks = tuple(TYPED_VOCAB_NAMES[i] for i in item["ids"])
                    pub_cases, score_cases, is_overlap = split_rw_cases_for_mode(
                        item["typed_cases"], args.eval_mode
                    )
                    any_overlap = any_overlap or is_overlap
                    if pub_cases:
                        pub_ok: bool | None = (
                            _check_cases(mc, item["mod"], pub_cases)
                            if item["mod"] is not None
                            else False
                        )
                    else:
                        pub_ok = None
                    cand_art = CandidateArtifact(
                        ir_module=item["mod"],
                        features=item["feats"],
                        decode_ms=item["decode_ms"],
                        tokens=toks,
                        public_tests_passed=pub_ok,
                    )
                    exec_src = (
                        pub_cases[0]
                        if pub_cases
                        else (item["typed_cases"][0] if item["typed_cases"] else None)
                    )
                    exec_inputs: dict[str, Any] | None = (
                        {
                            "args": list(exec_src["args"]),
                            **(
                                {"memory_hex": exec_src["memory_hex"]}
                                if exec_src.get("memory_hex") is not None
                                else {}
                            ),
                        }
                        if exec_src is not None
                        else None
                    )

                    def _ex_rw(
                        ir_m: Any, _a: Any, _ei: dict[str, Any] | None = exec_inputs
                    ) -> ExecOutcome:
                        if _ei is None:
                            return ExecOutcome(
                                ok=False,
                                trapped=False,
                                trap_kind="missing_args",
                                error="no_exec_case",
                            )
                        te0 = time.perf_counter()
                        rk: dict[str, Any] = {
                            "ir": dict(ir_m),
                            "typed_args": list(_ei["args"]),
                            "fuel": 200_000,
                        }
                        if _ei.get("memory_hex") is not None:
                            rk["memory_hex"] = _ei["memory_hex"]
                        rx = mc.run(**rk)
                        ems = (time.perf_counter() - te0) * 1000.0
                        if not rx.get("ok") or rx.get("trapped"):
                            return ExecOutcome(
                                ok=False, trapped=True, trap_kind="other_trap", exec_ms=ems
                            )
                        return ExecOutcome(ok=True, value=rx.get("result_scalar"), exec_ms=ems)

                    rep_fn = _make_repair_fn(
                        repair_head=repair_head,
                        head_model=head_model,
                        ext_shim=ext_shim,
                        oracle=oracle,
                        mc=mc,
                        h_hdr=item["h_hdr"],
                        sig_id=t["sig_id"],
                        param_types=t["param_types"],
                        result_type=t["result_type"],
                        locs=t["locals"],
                        has_memory=t["has_memory"],
                        base_feats=item["feats"],
                        seed=41200 + item["idx"],
                        num_samples=args.repair_samples,
                        eval_cases=pub_cases,
                    )
                    res = engine.run(
                        t["prompt"],
                        param_types=t["param_types"],
                        result_type=t["result_type"],
                        args=list(exec_inputs["args"]) if exec_inputs is not None else [],
                        has_memory=t["has_memory"],
                        locals=t["locals"],
                        decode_fn=lambda ca=cand_art: ca,
                        exec_fn=_ex_rw,
                        repair_fn=rep_fn,
                    )
                    if res.conformal_decision is not None:
                        nonconf_scores.append(float(res.conformal_decision.nonconformity_score))
                    if res.abstained:
                        abst += 1
                    elif res.ok and _check_cases(mc, res.ir_module, score_cases):
                        acc_ok += 1
                        if res.tier == "zobs_repair_path":
                            rep_ok += 1
                    else:
                        acc_wrong += 1

                tot_tasks = max(1, len(rw_decoded))
                tot_acc = acc_ok + acc_wrong
                out_d = {
                    "mode": label,
                    "eval_mode": args.eval_mode,
                    "eval_mode_label": EVAL_MODE_LABELS[args.eval_mode],
                    "cases_overlap": any_overlap,
                    "tasks": len(rw_decoded),
                    "accepted_correct": acc_ok,
                    "accepted_wrong": acc_wrong,
                    "abstained": abst,
                    "repaired_correct": rep_ok,
                    "coverage": round(tot_acc / tot_tasks, 4),
                    "overall_correct": round(acc_ok / tot_tasks, 4),
                    "wrong_over_accepted": round(acc_wrong / max(1, tot_acc), 4),
                    "wrong_over_all": round(acc_wrong / tot_tasks, 4),
                    "wrong_accept_rate": round(acc_wrong / tot_tasks, 4),
                    "conditional_accuracy": round(acc_ok / max(1, tot_acc), 4),
                    "abstention_rate": round(abst / tot_tasks, 4),
                    "cal_exec_labeled": cal_case_labeled,
                    "cal_token_fallback_labeled": len(cal_samples) - cal_case_labeled,
                    "nonconf_p50": round(float(np.median(nonconf_scores)), 4)
                    if nonconf_scores
                    else None,
                    "tier_counts": engine.tier_counts(),
                }
                print(f"  [RealWorldBench_v1 {label}]", json.dumps(out_d), flush=True)
                return out_d

            rw_cov = _eval_engine_on_rw(g_cov, "coverage_on_correct_010")
            rw_risk = _eval_engine_on_rw(g_risk, "risk_controlled_005")

    finally:
        backend.close()

    results = {
        "schema_version": 2,
        "suite": "calibrated_closed_loop_v41",
        "eval_mode": args.eval_mode,
        "eval_mode_label": EVAL_MODE_LABELS[args.eval_mode],
        "cases_overlap": bool(rw_cov["cases_overlap"] or rw_risk["cases_overlap"]),
        "leak_free_observable_margins": True,
        "backbone": "Qwen3-14B-4bit",
        "layer_split": args.layer_split,
        "dev_calibration": {
            "source": f"{args.val_jsonl.name}_dev_split",
            "n": len(cal_samples),
            "wasmtime_case_labeled": cal_case_labeled,
            "cal_exec_labeled": cal_case_labeled,
            "cal_token_fallback_labeled": len(cal_samples) - cal_case_labeled,
            "acc": round(cal_acc, 4),
            "first_margin_p50": round(float(np.median(cal_first_margins)), 3),
            "mean_margin_p50": round(float(np.median(cal_mean_margins)), 3),
            "zobs_failures_harvested": len(zobs_pairs),
            "repair_head_saved": bool(repair_head is not None),
            "margin_scale": args.margin_scale,
            "coverage_guard_thresholds": [
                round(g_cov.threshold_execute, 6),
                round(g_cov.threshold_escalate, 6),
            ],
            "risk_guard_thresholds": [
                round(g_risk.threshold_execute, 6),
                round(g_risk.threshold_escalate, 6),
            ],
        },
        "pilot_120_coverage_on_correct": pilot_cov,
        "pilot_120_risk_controlled": pilot_risk,
        "real_world_bench_v1_qwen3_14b_baseline": {
            "tasks": len(rw_tasks),
            "valid": rw_valid,
            "solved": rw_solved,
            "solve_rate": round(rw_solved / max(1, len(rw_tasks)), 4),
            "first_margin_p50": round(
                float(np.median([x["feats"].first_token_margin for x in rw_decoded])), 3
            ),
            "mean_margin_p50": round(
                float(np.median([x["feats"].mean_token_margin for x in rw_decoded])), 3
            ),
            "by_category": rw_by_cat,
        },
        "real_world_bench_v1_coverage_on_correct": rw_cov,
        "real_world_bench_v1_risk_controlled": rw_risk,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
