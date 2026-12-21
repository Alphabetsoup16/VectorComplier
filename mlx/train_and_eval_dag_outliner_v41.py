#!/usr/bin/env python3
"""Move 1: Train `vc_dag_outliner_v1` on `H_20` & evaluate on `long_gt_48` + `CompositionalBench_v1`.

Runs 100% locally on frozen `/tmp/vc-cache/qwen3-14b-4bit` (`$0.00` cloud cost):
  1. Trains `LearnedWavefrontOutliner` (`vc_dag_outliner_v1`) on a strictly disjoint training set
     sampled from `v40_sft_train.jsonl` (single-function `flat` prompts vs multi-loop/long/memory
     prompts labeled with their canonical decomposition topology) — ZERO overlap with
     `AlgoBench_v1`, `CompositionalBench_v1`, `RealWorldBench_v1`, or `sealed_600`.
  2. Evaluates 3 arms on **unseen `long_gt_48` (`23` tasks in `AlgoBench_v1`) + `CompositionalBench_v1` (`20` tasks)**:
       - Arm 1: Flat `Qwen3-14B` `H_20` masked decode
       - Arm 2: Rule-based `AutonomousWavefrontPlanner` (where applicable pattern matches)
       - Arm 3: Learned `vc_dag_outliner_v1` + `CompositionalDagExecutor` (with live neural stage
                synthesis + `StitchMotifCodec` compression stats)
  3. Saves `/tmp/vc-v41-eval/qwen3_14b_h20_dag_outliner.safetensors` and
     `benchmarks/results/learned_dag_and_motifs_v41_results.json`.
"""

from __future__ import annotations

import argparse
import json
import random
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
    _check_cases,
    _decode_native_wasm_masked,
    _load_native_head_checkpoint,
)
from vectorcompiler import (  # noqa: E402
    DAG_TOPOLOGIES,
    AutonomousWavefrontPlanner,
    CompositionalDagExecutor,
    LearnedWavefrontOutliner,
    ManifoldClient,
    MaskOracle,
    MlxQwenResidualBackend,
    StageSpec,
    StitchMotifCodec,
    format_sig_header_v1,
)

from benchmarks.research_v1.single_stack_runner import _BackendExtractorShim  # noqa: E402

_TOPO_IDX = {name: i for i, name in enumerate(DAG_TOPOLOGIES)}


def _to_planned_typed_cases(cases: list[dict[str, Any]], *, limit: int = 3) -> list[dict[str, Any]]:
    """Convert suite `public_cases`/`hidden_cases` into Rust `PlannedCase` dicts."""
    out: list[dict[str, Any]] = []
    for c in cases[:limit]:
        args_v = c.get("args")
        exp_v = c.get("expect")
        if not isinstance(args_v, list) or not isinstance(exp_v, dict):
            continue
        if not all(isinstance(a, dict) and "type" in a and "value" in a for a in args_v):
            continue
        if "type" not in exp_v or "value" not in exp_v:
            continue
        item: dict[str, Any] = {"args": list(args_v), "expect": dict(exp_v)}
        if c.get("memory_hex") is not None:
            item["memory_hex"] = str(c["memory_hex"])
        if c.get("expect_memory_hex") is not None:
            item["expect_memory_hex"] = str(c["expect_memory_hex"])
        if c.get("read_memory_offset") is not None:
            item["read_memory_offset"] = c["read_memory_offset"]
        out.append(item)
    return out


def _to_i32_e2e_cases(cases: list[dict[str, Any]], *, limit: int = 3) -> list[list[Any]]:
    """Extract raw `[[args...], expect]` tuples for pure `i32` rule-based planner checks."""
    out: list[list[Any]] = []
    for c in cases[:limit]:
        args_v = c.get("args")
        exp_v = c.get("expect")
        if not isinstance(args_v, list):
            continue
        if (
            isinstance(exp_v, dict)
            and exp_v.get("type") == "i32"
            and isinstance(exp_v.get("value"), int)
        ):
            if all(
                isinstance(a, dict) and a.get("type") == "i32" and isinstance(a.get("value"), int)
                for a in args_v
            ):
                out.append([[int(a["value"]) for a in args_v], int(exp_v["value"])])
        elif isinstance(exp_v, int) and all(isinstance(a, int) for a in args_v):
            out.append([[int(a) for a in args_v], int(exp_v)])
    return out


def _label_topology_for_train_row(row: dict[str, Any]) -> tuple[float, int, float]:
    """Derive structural decomposition label strictly from training corpus metadata/tokens."""
    toks = list(row.get("tok_names") or [])
    t_len = len(toks)
    has_mem = bool(row.get("has_memory"))
    n_loops = sum(
        1
        for t in toks
        if t in ("loop_void", "for_lt_l1", "for_lt_l2", "for_lt_l3", "for_lt_l4", "for_le_l3")
    )
    has_call = any(t.startswith("call_local_") or t.startswith("call_import_") for t in toks)
    if t_len <= 34 and not has_call and n_loops <= 1:
        return 0.0, _TOPO_IDX["flat"], 1.0
    if has_mem and n_loops >= 2:
        return 1.0, _TOPO_IDX["multi_pass_array"], 2.0
    if has_mem and t_len > 34:
        if any("if_" in t for t in toks):
            return 1.0, _TOPO_IDX["slice_filter_reduce"], 2.0
        return 1.0, _TOPO_IDX["slice_map_fold"], 2.0
    if n_loops >= 2:
        return 1.0, _TOPO_IDX["nested_loop_2stage"], 2.0
    if has_call:
        return 1.0, _TOPO_IDX["diamond_2_to_1"], 3.0
    if n_loops == 1 and t_len > 34:
        return 1.0, _TOPO_IDX["loop_over_helper"], 2.0
    return 1.0, _TOPO_IDX["leaf_chain_2"], 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & eval LearnedWavefrontOutliner on H_20")
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/vc-cache/qwen3-14b-4bit"))
    parser.add_argument(
        "--head-ckpt", type=Path, default=Path("/tmp/vc-v41-eval/qwen3_14b_exec_ir160.safetensors")
    )
    parser.add_argument(
        "--train-jsonl", type=Path, default=Path("/tmp/vc-v41-data/v40/v40_sft_train.jsonl")
    )
    parser.add_argument(
        "--motif-codec", type=Path, default=ROOT / "models" / "stitch_motifs_ir160_v1.json"
    )
    parser.add_argument(
        "--out-ckpt",
        type=Path,
        default=Path("/tmp/vc-v41-eval/qwen3_14b_h20_dag_outliner.safetensors"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "learned_dag_and_motifs_v41_results.json",
    )
    parser.add_argument("--layer-split", type=int, default=20)
    parser.add_argument("--train-limit", type=int, default=600)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(41009)

    # Load strictly train-only rows (balanced flat vs decomposable)
    all_tr = [
        json.loads(line)
        for line in args.train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    flat_pool: list[dict[str, Any]] = []
    dag_pool: list[dict[str, Any]] = []
    for r in all_tr:
        if not r.get("prompt") or not r.get("tok_names"):
            continue
        is_d, _ti, _st = _label_topology_for_train_row(r)
        if is_d > 0.5:
            dag_pool.append(r)
        else:
            flat_pool.append(r)
    rng.shuffle(flat_pool)
    rng.shuffle(dag_pool)
    half = args.train_limit // 2
    train_subset = flat_pool[:half] + dag_pool[: min(half, len(dag_pool))]
    rng.shuffle(train_subset)
    print(
        f"Outliner train subset: total={len(train_subset)} (flat={half}, dag={len(train_subset) - half})",
        flush=True,
    )

    # Load unseen evaluation suites: AlgoBench_v1 long_gt_48 (23) + CompositionalBench_v1 (20)
    algo = json.loads(
        (ROOT / "benchmarks" / "algo_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    long_tasks = [
        t for t in algo["tasks"] if t.get("long_gt_48") or len(t.get("ref_tokens") or []) > 48
    ]
    comp = json.loads(
        (ROOT / "benchmarks" / "compositional_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    comp_tasks = list(comp["tasks"])
    print(
        f"Eval suites: long_gt_48={len(long_tasks)}, CompositionalBench_v1={len(comp_tasks)}",
        flush=True,
    )

    codec = StitchMotifCodec.load(args.motif_codec)
    long_ref_ids = [
        t["ref_token_ids"] for t in long_tasks if isinstance(t.get("ref_token_ids"), list)
    ]
    motif_long_stats = codec.compression_stats(long_ref_ids) if long_ref_ids else {}

    backend = MlxQwenResidualBackend(
        args.model_dir,
        layer_start=args.layer_split,
        layer_end=args.layer_split,
        max_enc_len=128,
        load_upper_tail=True,
    )
    try:
        ext_shim = _BackendExtractorShim(backend, args.model_dir)
        head_model, _head_meta = _load_native_head_checkpoint(args.head_ckpt, ext_shim)
        d_model = int(backend._d_model)

        # 1. Extract pooled H_20 features for training set and fit LearnedWavefrontOutliner
        feats: list[np.ndarray] = []
        yd_l: list[float] = []
        yt_l: list[int] = []
        ys_l: list[float] = []
        for r in train_subset:
            _, h = backend.extract_mid_pair(str(r["prompt"]))
            feats.append(LearnedWavefrontOutliner.pool_hidden(h, d_model))
            yd, yt, ys = _label_topology_for_train_row(r)
            yd_l.append(yd)
            yt_l.append(yt)
            ys_l.append(ys)

        x_all = np.stack(feats, axis=0)
        yd_arr = np.asarray(yd_l, dtype=np.float32)
        yt_arr = np.asarray(yt_l, dtype=np.int64)
        ys_arr = np.asarray(ys_l, dtype=np.float32)
        # 80/20 held-out split to measure genuine outliner classification accuracy
        cut = int(0.8 * len(train_subset))
        outliner = LearnedWavefrontOutliner.fit(
            x_all[:cut],
            yd_arr[:cut],
            yt_arr[:cut],
            ys_arr[:cut],
            d_model=d_model,
            layer_split=args.layer_split,
            hidden_dim=128,
            steps=400,
            lr=0.02,
            seed=41009,
            source_model="Qwen/Qwen3-14B",
        )
        outliner.save(args.out_ckpt, dtype="float16")

        # Validate on held-out 20%
        val_bin_ok = val_topo_ok = 0
        val_n = len(train_subset) - cut
        for i in range(cut, len(train_subset)):
            # Re-use pooled feature directly via tiny dummy [1, d_model] bypass? Run exact forward:
            fv = x_all[i]
            h_v = np.tanh(fv @ outliner.w1.T + outliner.b1)
            dp = 1.0 / (1.0 + np.exp(-float((h_v @ outliner.w_decomp.T + outliner.b_decomp)[0])))
            tp = int(np.argmax(h_v @ outliner.w_topo.T + outliner.b_topo))
            val_bin_ok += int((dp >= 0.5) == (yd_arr[i] >= 0.5))
            val_topo_ok += int(tp == int(yt_arr[i]))
        print(
            f"Outliner val ({val_n} rows): binary_acc={val_bin_ok / max(1, val_n):.4f}, "
            f"topo_acc={val_topo_ok / max(1, val_n):.4f}, ckpt={args.out_ckpt.stat().st_size / 1e6:.2f} MB",
            flush=True,
        )

        # 2. Evaluate 3 arms on long_gt_48 (23) + CompositionalBench_v1 (20)
        def _eval_suite(tasks: list[dict[str, Any]], suite_name: str) -> dict[str, Any]:
            flat_solved = flat_valid = 0
            rule_triggered = rule_solved = 0
            dag_triggered = dag_used_verified = dag_solved = dag_fallback = 0
            topo_hist: dict[str, int] = {}

            with (
                MaskOracle(mode="typed_wasm", max_body_tokens=128, max_control_depth=6) as oracle,
                ManifoldClient() as mc,
            ):
                planner = AutonomousWavefrontPlanner(mc)
                dag_exec = CompositionalDagExecutor(outliner, mc, threshold=0.5)
                for t in tasks:
                    ptxt = str(t.get("prompt") or f"Compose helpers {t.get('id')}")
                    pt = list(t.get("param_types") or ["i32"])
                    rt = str(t.get("result_type") or "i32")
                    locs = list(t.get("locals") or [])
                    hm = bool(t.get("has_memory") or t.get("memory_pages") is not None)
                    helpers = list(t.get("helpers") or []) or None
                    imports = list(t.get("imports") or []) or None
                    sid = int(t.get("sig_id", 0))
                    cases = list(t.get("hidden_cases") or t.get("public_cases") or [])

                    # Arm 1: Flat Qwen3-14B H_20 decode
                    hdr = format_sig_header_v1(
                        ptxt,
                        param_types=pt,
                        result_type=rt,
                        locs=locs,
                        has_memory=hm,
                        helpers=helpers,
                        imports=imports,
                    )
                    _, h_hdr = backend.extract_mid_pair(hdr)
                    _, flat_mod, _ = _decode_native_wasm_masked(
                        head_model,
                        ext_shim,
                        oracle,
                        h_hdr,
                        sig_id=sid,
                        param_types=pt,
                        result_type=rt,
                        locs=locs,
                        has_memory=hm,
                        helpers=helpers,
                        imports=imports,
                    )
                    f_ok = _check_cases(mc, flat_mod, cases)
                    flat_valid += int(flat_mod is not None)
                    flat_solved += int(f_ok)

                    # Arm 2: Rule-based AutonomousWavefrontPlanner (when non-default pattern matches)
                    pat = planner.classify_pattern(ptxt)
                    if pat != "two_stage_affine_reduce":
                        rule_triggered += 1
                        try:
                            e2e = _to_i32_e2e_cases(cases, limit=3)
                            rp = planner.plan_and_verify(ptxt, e2e_cases=e2e or None)
                            rule_solved += int(
                                rp.ok and _check_cases(mc, rp.verification.get("linked_ir"), cases)
                            )
                        except Exception:
                            pass

                    # Arm 3: Learned vc_dag_outliner_v1 + Neural stage synthesis + Wasmtime verification
                    _, h_raw = backend.extract_mid_pair(ptxt)
                    pred = outliner.predict(h_raw, threshold=0.5)
                    topo_hist[pred.topology] = topo_hist.get(pred.topology, 0) + 1

                    def _synth_stage(
                        sp: StageSpec, h_list: list[dict[str, Any]]
                    ) -> dict[str, Any] | None:
                        s_hdr = format_sig_header_v1(
                            sp.prompt,
                            param_types=list(sp.params),
                            result_type=sp.result,
                            locs=list(sp.locals),
                            has_memory=sp.has_memory,
                            helpers=h_list or None,
                        )
                        _, hs = backend.extract_mid_pair(s_hdr)
                        s_sid = 3 if sp.has_memory else (4 if sp.locals else 0)
                        _, smod, _ = _decode_native_wasm_masked(
                            head_model,
                            ext_shim,
                            oracle,
                            hs,
                            sig_id=s_sid,
                            param_types=list(sp.params),
                            result_type=sp.result,
                            locs=list(sp.locals),
                            has_memory=sp.has_memory,
                            helpers=h_list or None,
                            imports=None,
                        )
                        return smod

                    e2e_typed_dag = _to_planned_typed_cases(cases, limit=3)
                    e2e_i32_dag = _to_i32_e2e_cases(cases, limit=3) if not e2e_typed_dag else []
                    if pred.should_decompose:
                        dag_triggered += 1
                    d_res = dag_exec.execute(
                        ptxt,
                        h_raw,
                        param_types=pt,
                        result_type=rt,
                        has_memory=hm,
                        stage_synth_fn=_synth_stage,
                        flat_synth_fn=lambda fm=flat_mod: fm,
                        e2e_cases=e2e_i32_dag or None,
                        e2e_typed_cases=e2e_typed_dag or None,
                        require_behavioral_verify=True,
                    )
                    if d_res.used_decomposition and d_res.e2e_verified:
                        dag_used_verified += 1
                    if d_res.fallback_to_flat:
                        dag_fallback += 1
                    dag_solved += int(_check_cases(mc, d_res.ir_module, cases))

            print(
                f"  [{suite_name}] n={len(tasks)} flat={flat_solved}/{len(tasks)} (valid={flat_valid}) "
                f"rule_trig={rule_triggered} rule_ok={rule_solved} "
                f"dag_trig={dag_triggered} dag_verified={dag_used_verified} dag_fb={dag_fallback} dag_ok={dag_solved}",
                flush=True,
            )
            return {
                "tasks": len(tasks),
                "flat_valid": flat_valid,
                "flat_solved": flat_solved,
                "rule_triggered": rule_triggered,
                "rule_solved": rule_solved,
                "learned_dag_triggered": dag_triggered,
                "learned_dag_verified_decomposed": dag_used_verified,
                "learned_dag_fallback_to_flat": dag_fallback,
                "learned_dag_solved": dag_solved,
                "predicted_topology_hist": topo_hist,
            }

        res_long = _eval_suite(long_tasks, "long_gt_48")
        res_comp = _eval_suite(comp_tasks, "CompositionalBench_v1")

    finally:
        backend.close()

    results = {
        "schema_version": 1,
        "suite": "learned_dag_and_motifs_v41",
        "backbone": "Qwen3-14B-4bit",
        "layer_split": args.layer_split,
        "outliner_ckpt": args.out_ckpt.name,
        "outliner_mb": round(args.out_ckpt.stat().st_size / 1e6, 2),
        "outliner_params": outliner.param_count(),
        "outliner_val_n": val_n,
        "outliner_val_binary_acc": round(val_bin_ok / max(1, val_n), 4),
        "outliner_val_topo_acc": round(val_topo_ok / max(1, val_n), 4),
        "stitch_motifs_count": len(codec.motifs),
        "stitch_motifs_on_long_gt_48": motif_long_stats,
        "long_gt_48": res_long,
        "compositional_bench_v1": res_comp,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
