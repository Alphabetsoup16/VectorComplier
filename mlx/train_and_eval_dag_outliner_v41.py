#!/usr/bin/env python3
"""Move 1: Train `vc_dag_outliner_v1` on `H_20` & evaluate on `long_gt_48` + `CompositionalBench_v1`.

Runs 100% locally on frozen `/tmp/vc-cache/qwen3-14b-4bit` (`$0.00` cloud cost):
  1. Trains `LearnedWavefrontOutliner` (`vc_dag_outliner_v1`) on a strictly disjoint training set
     sampled from `v40_sft_train.jsonl` (single-function `flat` prompts vs multi-loop/long/memory
     prompts labeled with their canonical decomposition topology) — ZERO overlap with
     `AlgoBench_v1`, `CompositionalBench_v1`, `RealWorldBench_v1`, or `sealed_600`.
  2. Evaluates 4 arms on unseen `long_gt_48` (`23` tasks in `AlgoBench_v1`) and
     `CompositionalBench_v1` (`20` tasks):
       - Arm 1: Flat `Qwen3-14B` `H_20` masked greedy decode
       - Arm 2: Flat `Qwen3-14B` `H_20` `FLEx-BoK` (`K=--stage-k`, selecting strictly on `public_cases`)
       - Arm 3: Rule-based `AutonomousWavefrontPlanner` (where applicable pattern matches)
       - Arm 4: Learned `vc_dag_outliner_v1` + `MlxQwenStagePlanner` (for tasks without pre-supplied
                helpers) + `CompositionalDagExecutor` (`K=--stage-k` neural stage synthesis, selecting
                strictly on `public_cases`, verifying `call_local` usage & Wasmtime linking)
     EVERY arm is scored strictly on unseen `hidden_cases` (and `all_cases` is also reported).
  3. Saves outliner checkpoint and JSON report (`benchmarks/results/learned_dag_and_motifs_v41_results.json`).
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

from dag_stage_planner import MlxQwenStagePlanner, describe_compositional_task  # noqa: E402
from train_native_wasm_head_7b import (  # noqa: E402
    MAX_SEQ_LEN,
    TYPED_BOS_ID,
    TYPED_VOCAB_NAMES,
    _check_cases,
    _decode_native_wasm_k_candidates,
    _decode_native_wasm_masked,
    _load_native_head_checkpoint,
    _masked_sample,
    _query_mask_valid_ids,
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


def _to_planned_typed_cases(cases: list[dict[str, Any]], *, limit: int = 6) -> list[dict[str, Any]]:
    """Convert suite `public_cases` into Rust `PlannedCase` dicts."""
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


def _to_i32_e2e_cases(cases: list[dict[str, Any]], *, limit: int = 6) -> list[list[Any]]:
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


def _sample_stage_candidates(
    model: Any,
    ext: Any,
    oracle: MaskOracle,
    h20_np: np.ndarray,
    *,
    sig_id: int,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    has_memory: bool,
    helpers: list[dict[str, Any]] | None,
    imports: list[dict[str, Any]] | None,
    k: int = 12,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate `k` deduplicated valid masked IR candidates (greedy + top-2 margin forks + temp)."""
    h_mx = mx.array(h20_np[None, :, :], dtype=mx.float16)
    init_logits, base_kv, base_offset = model.forward_kv_prefill(h_mx, sig_id, [TYPED_BOS_ID], ext)
    mx.eval(init_logits, base_kv)
    init_np = np.asarray(init_logits[0], dtype=np.float32)

    rng = np.random.default_rng(seed)
    seen: set[tuple[int, ...]] = set()
    mods: list[dict[str, Any]] = []
    fork_points: list[tuple[float, list[int], int]] = []

    def _rollout(
        forced_prefix: list[int],
        forced_alt: int | None,
        temp: float,
        record_forks: bool,
    ) -> tuple[list[int], list[str]]:
        logits_np = init_np
        kv_cur = base_kv
        offset = base_offset
        tok_ids: list[int] = []
        tok_names: list[str] = []
        for step in range(MAX_SEQ_LEN):
            valid_ids, _ = _query_mask_valid_ids(
                oracle,
                tok_names,
                param_types=param_types,
                result_type=result_type,
                locs=locs,
                has_memory=has_memory,
                helpers=helpers,
                imports=imports,
            )
            if not valid_ids:
                break
            if step < len(forced_prefix) and forced_prefix[step] in valid_ids:
                nxt = forced_prefix[step]
            elif step == len(forced_prefix) and forced_alt is not None and forced_alt in valid_ids:
                nxt = forced_alt
            else:
                if record_forks and len(valid_ids) >= 2:
                    vals = [(float(logits_np[v]), int(v)) for v in valid_ids]
                    vals.sort(reverse=True)
                    margin = vals[0][0] - vals[1][0]
                    fork_points.append((margin, list(tok_ids), vals[1][1]))
                nxt = _masked_sample(logits_np, valid_ids, rng, temp)
            tok_ids.append(nxt)
            tname = TYPED_VOCAB_NAMES[nxt]
            tok_names.append(tname)
            if tname == "return":
                break
            nxt_logits, kv_cur = model.forward_kv_step(nxt, kv_cur, offset, ext)
            mx.eval(nxt_logits)
            logits_np = np.asarray(nxt_logits, dtype=np.float32)
            offset += 1
        return tok_ids, tok_names

    # Attempt 0: pure greedy + record lowest-margin top-2 decision points
    g_ids, g_names = _rollout([], None, 0.0, record_forks=True)
    fork_points.sort(key=lambda t: t[0])

    def _commit(tok_ids: list[int], tok_names: list[str]) -> None:
        key = tuple(tok_ids)
        if key in seen:
            return
        seen.add(key)
        _, mod = _query_mask_valid_ids(
            oracle,
            tok_names,
            param_types=param_types,
            result_type=result_type,
            locs=locs,
            has_memory=has_memory,
            helpers=helpers,
            imports=imports,
        )
        if isinstance(mod, dict):
            mods.append(mod)

    _commit(g_ids, g_names)

    # Attempts 1..min(4, k-1): deterministic top-2 margin prefix-forking
    n_forks = min(4, max(0, k - 1), len(fork_points))
    for fi in range(n_forks):
        _m, pref, alt = fork_points[fi]
        f_ids, f_names = _rollout(pref, alt, 0.0 if fi < 2 else 0.25, record_forks=False)
        _commit(f_ids, f_names)

    # Remaining attempts: progressive temperature sampling
    for idx in range(1 + n_forks, max(1, k)):
        temp = min(0.95, 0.45 + 0.07 * (idx - n_forks))
        s_ids, s_names = _rollout([], None, temp, record_forks=False)
        _commit(s_ids, s_names)

    return mods


def _infer_stage_sig_id(sp: StageSpec) -> int:
    if sp.has_memory:
        return 3
    params = list(getattr(sp, "params", ()) or ())
    if sp.result == "i64" or "i64" in params:
        return 1
    if sp.result == "f32" or "f32" in params:
        return 2
    if sp.locals:
        return 4
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & eval LearnedWavefrontOutliner on H_20")
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/vc-cache/qwen3-14b-4bit"))
    parser.add_argument(
        "--head-ckpt", type=Path, default=Path("/tmp/vc-v44-eval/qwen3_14b_exec_ir160.safetensors")
    )
    parser.add_argument(
        "--train-jsonl", type=Path, default=Path("/tmp/vc-v44-data/v40/v40_sft_train.jsonl")
    )
    parser.add_argument(
        "--motif-codec", type=Path, default=ROOT / "models" / "stitch_motifs_ir160_v1.json"
    )
    parser.add_argument(
        "--out-ckpt",
        type=Path,
        default=Path("/tmp/vc-v44-eval/qwen3_14b_h20_dag_outliner.safetensors"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "learned_dag_and_motifs_v41_results.json",
    )
    parser.add_argument("--layer-split", type=int, default=20)
    parser.add_argument("--train-limit", type=int, default=1000)
    parser.add_argument("--stage-k", type=int, default=12)
    parser.add_argument("--max-stage-beam", type=int, default=4)
    parser.add_argument(
        "--comp-prompt-mode",
        choices=["pbe", "nl", "both"],
        default="pbe",
        help="Prompt regime for CompositionalBench_v1: pbe (examples+helper), nl (operational NL matching comp_20), or both.",
    )
    parser.add_argument(
        "--allow-planner-unit-cases",
        action="store_true",
        help="Allow the DAG stage planner to emit 2-3 compact unit_cases on Stage 0 helper.",
    )
    parser.add_argument("--load-outliner-ckpt", type=Path, default=None)
    parser.add_argument("--skip-long", action="store_true")
    parser.add_argument(
        "--skip-comp",
        action="store_true",
        help="Skip CompositionalBench_v1 evaluation (useful for targeted long_gt_48 recapture).",
    )
    parser.add_argument(
        "--use-backbone-planner", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--combination-order",
        choices=["product", "breadth_balanced", "best_first_rank"],
        default="product",
        help="Deterministic stage beam combination search order (default: product).",
    )
    parser.add_argument(
        "--verify-helper-execution-runtime",
        action="store_true",
        default=False,
        help="Run isolated Wasmtime trap-poison checks to record dynamic helper execution.",
    )
    parser.add_argument(
        "--save-dev-candidates-path",
        type=Path,
        default=None,
        help="Optional path to save bounded, sanitized public-only per-attempt records for CPU replay.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(41009)

    if args.load_outliner_ckpt is None:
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
    else:
        train_subset = []
        print(f"Loading pre-trained outliner: {args.load_outliner_ckpt}", flush=True)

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
        stage_planner = (
            MlxQwenStagePlanner(
                backend,
                max_new_tokens=(320 if args.allow_planner_unit_cases else 220),
                allow_unit_cases=args.allow_planner_unit_cases,
            )
            if args.use_backbone_planner
            else None
        )

        if args.load_outliner_ckpt is not None:
            outliner = LearnedWavefrontOutliner.load(args.load_outliner_ckpt)
            outliner_ckpt_path = args.load_outliner_ckpt
            val_n = val_bin_ok = val_topo_ok = 0
        else:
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
            outliner_ckpt_path = args.out_ckpt

            val_bin_ok = val_topo_ok = 0
            val_n = len(train_subset) - cut
            for i in range(cut, len(train_subset)):
                fv = x_all[i]
                h_v = np.tanh(fv @ outliner.w1.T + outliner.b1)
                dp = 1.0 / (
                    1.0 + np.exp(-float((h_v @ outliner.w_decomp.T + outliner.b_decomp)[0]))
                )
                tp = int(np.argmax(h_v @ outliner.w_topo.T + outliner.b_topo))
                val_bin_ok += int((dp >= 0.5) == (yd_arr[i] >= 0.5))
                val_topo_ok += int(tp == int(yt_arr[i]))
            print(
                f"Outliner val ({val_n} rows): binary_acc={val_bin_ok / max(1, val_n):.4f}, "
                f"topo_acc={val_topo_ok / max(1, val_n):.4f}, ckpt={outliner_ckpt_path.stat().st_size / 1e6:.2f} MB",
                flush=True,
            )

        def _eval_suite(
            tasks: list[dict[str, Any]],
            suite_name: str,
            *,
            is_comp: bool,
            comp_mode: str = "pbe",
        ) -> dict[str, Any]:
            nl_prompt_map: dict[str, str] = {}
            if is_comp and comp_mode == "nl":
                from train_direct_v2_and_feedback import _comp_bench_prompts

                for _t_nl, _p_nl in _comp_bench_prompts({"tasks": tasks}):
                    nl_prompt_map[str(_t_nl["id"])] = _p_nl
            flat_valid = flat_solved_hid = flat_solved_all = 0
            flex_solved_hid = flex_solved_all = 0
            rule_triggered = rule_solved_hid = 0
            dag_triggered = dag_used_verified = dag_call_verified = 0
            dag_fallback = dag_solved_hid = dag_solved_all = 0
            dag_win_ids: list[str] = []
            dag_decomposed_hid_ids: set[str] = set()
            dag_fail_reasons: dict[str, int] = {}
            dag_attempt_failure_counts: dict[str, int] = {}
            dag_task_failure_counts: dict[str, int] = {}
            dag_helper_static_present = 0
            dag_helper_runtime_executed = 0
            dag_helper_runtime_unknown = 0
            dev_candidate_records: list[dict[str, Any]] = []
            topo_hist: dict[str, int] = {}
            planner_parsed = planner_attempted = 0
            flat_ids_hid: set[str] = set()
            flex_ids_hid: set[str] = set()
            dag_ids_hid: set[str] = set()

            with (
                MaskOracle(mode="typed_wasm", max_body_tokens=128, max_control_depth=6) as oracle,
                ManifoldClient() as mc,
            ):
                planner = AutonomousWavefrontPlanner(mc)
                dag_exec = CompositionalDagExecutor(outliner, mc, threshold=0.5)
                for idx_t, t in enumerate(tasks):
                    tid = str(t.get("id") or f"task_{idx_t}")
                    override_specs: list[StageSpec] | None = None
                    if is_comp:
                        ptxt, override_specs = describe_compositional_task(t)
                        if comp_mode == "nl" and tid in nl_prompt_map:
                            ptxt = nl_prompt_map[tid]
                            if override_specs:
                                last_sp = override_specs[-1]
                                override_specs = [
                                    *override_specs[:-1],
                                    StageSpec(
                                        name=last_sp.name,
                                        prompt=ptxt,
                                        params=last_sp.params,
                                        result=last_sp.result,
                                        locals=last_sp.locals,
                                        depends_on=last_sp.depends_on,
                                        has_memory=last_sp.has_memory,
                                    ),
                                ]
                    else:
                        ptxt = str(t.get("prompt") or tid)
                    pt = list(t.get("param_types") or ["i32"])
                    rt = str(t.get("result_type") or "i32")
                    locs = list(t.get("locals") or [])
                    hm = bool(t.get("has_memory") or t.get("memory_pages") is not None)
                    helpers = list(t.get("helpers") or []) or None
                    imports = list(t.get("imports") or []) or None
                    sid = int(t.get("sig_id", 0))
                    pub_cases = list(t.get("public_cases") or [])
                    hid_cases = list(t.get("hidden_cases") or pub_cases)
                    all_cases = pub_cases + list(t.get("hidden_cases") or [])
                    if not pub_cases:
                        raise ValueError(f"Task {tid} missing disjoint public_cases")

                    # Arm 1: Flat Qwen3-14B H_20 greedy decode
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
                    flat_valid += int(flat_mod is not None)
                    if _check_cases(mc, flat_mod, hid_cases):
                        flat_solved_hid += 1
                        flat_ids_hid.add(tid)
                    if _check_cases(mc, flat_mod, all_cases):
                        flat_solved_all += 1

                    # Arm 2: Flat FLEx-BoK (strictly selects on public_cases, scored on hidden_cases!)
                    _, flex_mod, _, _, _ = _decode_native_wasm_k_candidates(
                        head_model,
                        ext_shim,
                        oracle,
                        mc,
                        h_hdr,
                        sig_id=sid,
                        param_types=pt,
                        result_type=rt,
                        locs=locs,
                        has_memory=hm,
                        helpers=helpers,
                        imports=imports,
                        cases=pub_cases,
                        k=args.stage_k,
                        temperature=0.55,
                        seed=41009 + idx_t,
                        flex_alpha=1.8,
                        turn2_k=0,
                    )
                    if _check_cases(mc, flex_mod, hid_cases):
                        flex_solved_hid += 1
                        flex_ids_hid.add(tid)
                    if _check_cases(mc, flex_mod, all_cases):
                        flex_solved_all += 1

                    # Arm 3: Rule-based AutonomousWavefrontPlanner
                    pat = planner.classify_pattern(ptxt)
                    if pat != "two_stage_affine_reduce":
                        rule_triggered += 1
                        try:
                            e2e = _to_i32_e2e_cases(pub_cases, limit=6)
                            rp = planner.plan_and_verify(ptxt, e2e_cases=e2e or None)
                            rule_solved_hid += int(
                                rp.ok
                                and _check_cases(mc, rp.verification.get("linked_ir"), hid_cases)
                            )
                        except Exception:
                            pass

                    # Arm 4: Learned Outliner + Backbone Stage Planner + Neural Stage Beam
                    # Import-only compositional tasks (`helpers=[]`, `imports=[...]`) are single-function
                    # calls, not multi-stage local DAGs — use `flex_mod` directly for those.
                    if is_comp and imports and override_specs is None:
                        _, h_raw = backend.extract_mid_pair(ptxt)
                        pred = outliner.predict(h_raw, threshold=0.5)
                        topo_hist[pred.topology] = topo_hist.get(pred.topology, 0) + 1
                        chosen_mod = flex_mod if flex_mod is not None else flat_mod
                        if _check_cases(mc, chosen_mod, hid_cases):
                            dag_solved_hid += 1
                            dag_ids_hid.add(tid)
                        if _check_cases(mc, chosen_mod, all_cases):
                            dag_solved_all += 1
                        if (idx_t + 1) % 5 == 0 or idx_t + 1 == len(tasks):
                            print(
                                f"    [{suite_name}] {idx_t + 1}/{len(tasks)} "
                                f"flat={flat_solved_hid} flex={flex_solved_hid} "
                                f"dag_ver={dag_used_verified} dag_hid={dag_solved_hid}",
                                flush=True,
                            )
                        continue

                    _, h_raw = backend.extract_mid_pair(ptxt)
                    pred = outliner.predict(h_raw, threshold=0.5)
                    topo_hist[pred.topology] = topo_hist.get(pred.topology, 0) + 1

                    task_planner_ok: bool | None = None
                    captured_planned_specs: list[dict[str, Any]] | None = None
                    captured_stage_candidates: dict[str, list[dict[str, Any]]] = {}

                    def _plan_fn(
                        p_in: str,
                        pr_in: Any,
                        pt_in: Any,
                        rt_in: str,
                        hm_in: bool,
                    ) -> list[StageSpec] | None:
                        nonlocal planner_attempted, planner_parsed, task_planner_ok
                        nonlocal captured_planned_specs
                        if stage_planner is None:
                            return None
                        planner_attempted += 1
                        res_sp = stage_planner.plan_stages(
                            p_in, pr_in.topology, pt_in, rt_in, hm_in
                        )
                        if res_sp:
                            planner_parsed += 1
                            task_planner_ok = True
                            if args.save_dev_candidates_path is not None:
                                captured_planned_specs = [
                                    {
                                        "name": s.name,
                                        "prompt": s.prompt,
                                        "params": list(s.params),
                                        "result": s.result,
                                        "locals": list(s.locals),
                                        "depends_on": list(s.depends_on),
                                        "has_memory": bool(s.has_memory),
                                        "unit_cases": list(s.unit_cases),
                                        "fixed_ir": s.fixed_ir,
                                    }
                                    for s in res_sp
                                ]
                        else:
                            task_planner_ok = False
                        return res_sp

                    def _synth_stage_cands(
                        sp: StageSpec,
                        h_list: list[dict[str, Any]],
                        _idx: int = idx_t,
                        _imp: list[dict[str, Any]] | None = imports,
                        _cap: dict[str, list[dict[str, Any]]] = captured_stage_candidates,
                    ) -> list[dict[str, Any]]:
                        s_hdr = format_sig_header_v1(
                            sp.prompt,
                            param_types=list(sp.params),
                            result_type=sp.result,
                            locs=list(sp.locals),
                            has_memory=sp.has_memory,
                            helpers=h_list or None,
                            imports=_imp if (is_comp and _imp) else None,
                        )
                        _, hs = backend.extract_mid_pair(s_hdr)
                        cands = _sample_stage_candidates(
                            head_model,
                            ext_shim,
                            oracle,
                            hs,
                            sig_id=_infer_stage_sig_id(sp),
                            param_types=list(sp.params),
                            result_type=sp.result,
                            locs=list(sp.locals),
                            has_memory=sp.has_memory,
                            helpers=h_list or None,
                            imports=_imp if (is_comp and _imp) else None,
                            k=args.stage_k,
                            seed=51009 + _idx * 17,
                        )
                        if args.save_dev_candidates_path is not None:
                            _cap[sp.name] = list(cands)
                        return cands

                    e2e_typed_pub = _to_planned_typed_cases(pub_cases, limit=6)
                    e2e_i32_pub = _to_i32_e2e_cases(pub_cases, limit=6) if not e2e_typed_pub else []
                    if pred.should_decompose or override_specs is not None:
                        dag_triggered += 1
                    d_res = dag_exec.execute(
                        ptxt,
                        h_raw,
                        param_types=pt,
                        result_type=rt,
                        has_memory=hm,
                        stage_synth_fn=lambda sp, hl: (
                            c[0] if (c := _synth_stage_cands(sp, hl)) else None
                        ),
                        stage_candidates_fn=_synth_stage_cands,
                        stage_planner_fn=(
                            _plan_fn
                            if (stage_planner is not None and not (is_comp and imports))
                            else None
                        ),
                        flat_synth_fn=lambda fm=flex_mod if flex_mod is not None else flat_mod: fm,
                        e2e_cases=e2e_i32_pub or None,
                        e2e_typed_cases=e2e_typed_pub or None,
                        require_behavioral_verify=True,
                        stage_specs_override=override_specs,
                        imports=imports if is_comp else None,
                        max_stage_beam=min(max(1, int(args.max_stage_beam)), args.stage_k),
                        max_combinations=max(16, int(args.max_stage_beam) * 4),
                        require_helper_call=not bool(imports and is_comp),
                        combination_order=str(args.combination_order),
                        verify_helper_execution_runtime=bool(args.verify_helper_execution_runtime),
                    )
                    if d_res.attempt_failure_counts:
                        for fk, fv in d_res.attempt_failure_counts.items():
                            dag_attempt_failure_counts[fk] = dag_attempt_failure_counts.get(
                                fk, 0
                            ) + int(fv)
                            dag_task_failure_counts[fk] = dag_task_failure_counts.get(fk, 0) + 1
                    if args.save_dev_candidates_path is not None:
                        # Strictly public-only snapshot for offline CPU search-order replay.
                        dev_rec = {
                            "suite": suite_name,
                            "task_id": tid,
                            "topology": pred.topology,
                            "should_decompose": bool(pred.should_decompose),
                            "decompose_prob": round(float(pred.decompose_prob), 6),
                            "planner_ok": task_planner_ok,
                            "param_types": list(pt),
                            "result_type": rt,
                            "has_memory": hm,
                            "imports": list(imports or []),
                            "flat_greedy_valid": bool(flat_mod is not None),
                            "flat_flex_k": int(args.stage_k),
                            "max_stage_beam": min(max(1, int(args.max_stage_beam)), args.stage_k),
                            "max_combinations": max(16, int(args.max_stage_beam) * 4),
                            "require_helper_call": not bool(imports and is_comp),
                            "e2e_typed_cases": list(e2e_typed_pub),
                            "e2e_i32_cases": list(e2e_i32_pub),
                            "planned_specs": captured_planned_specs,
                            "stage_candidates": captured_stage_candidates,
                            "combination_order": d_res.combination_order,
                            "used_decomposition": bool(d_res.used_decomposition),
                            "fallback_to_flat": bool(d_res.fallback_to_flat),
                            "reason": str(d_res.reason),
                            "helper_call_requirement": d_res.helper_call_requirement,
                            "static_target_present": d_res.static_target_present,
                            "helper_execution_status": d_res.helper_execution_status,
                            "search_coverage": d_res.search_coverage,
                            "attempt_failure_counts": d_res.attempt_failure_counts,
                            "attempt_records": d_res.attempt_records[:64],
                        }
                        dev_candidate_records.append(dev_rec)
                        cap_path = Path(args.save_dev_candidates_path)
                        cap_path.parent.mkdir(parents=True, exist_ok=True)
                        with cap_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(dev_rec, sort_keys=True) + "\n")
                    if d_res.used_decomposition and d_res.e2e_verified:
                        dag_used_verified += 1
                        if d_res.helper_calls_verified:
                            dag_call_verified += 1
                        if d_res.static_target_present is True:
                            dag_helper_static_present += 1
                        if d_res.helper_execution_status in (
                            "executed_all_cases",
                            "executed_some_cases",
                        ):
                            dag_helper_runtime_executed += 1
                        elif d_res.helper_execution_status == "unknown":
                            dag_helper_runtime_unknown += 1
                        if _check_cases(mc, d_res.ir_module, hid_cases):
                            dag_win_ids.append(tid)
                            dag_decomposed_hid_ids.add(tid)
                    if d_res.fallback_to_flat:
                        dag_fallback += 1
                        r_parts = str(d_res.reason).split(":")
                        r_key = ":".join(r_parts[:2])[:64] if len(r_parts) > 1 else r_parts[0][:64]
                        dag_fail_reasons[r_key] = dag_fail_reasons.get(r_key, 0) + 1
                    hid_ok = _check_cases(mc, d_res.ir_module, hid_cases)
                    if hid_ok:
                        dag_solved_hid += 1
                        dag_ids_hid.add(tid)
                    if _check_cases(mc, d_res.ir_module, all_cases):
                        dag_solved_all += 1

                    if not is_comp:
                        print(
                            f"    [{suite_name}] {idx_t + 1}/{len(tasks)} {tid} "
                            f"topo={pred.topology} planner_ok={task_planner_ok} "
                            f"dec={d_res.used_decomposition} reason={d_res.reason} hid_ok={hid_ok}",
                            flush=True,
                        )
                    elif (idx_t + 1) % 5 == 0 or idx_t + 1 == len(tasks):
                        print(
                            f"    [{suite_name}] {idx_t + 1}/{len(tasks)} "
                            f"flat={flat_solved_hid} flex={flex_solved_hid} "
                            f"dag_ver={dag_used_verified} dag_hid={dag_solved_hid}",
                            flush=True,
                        )

            print(
                f"  [{suite_name}] n={len(tasks)} flat_hid={flat_solved_hid}/{len(tasks)} "
                f"flex_hid={flex_solved_hid}/{len(tasks)} rule_hid={rule_solved_hid}/{rule_triggered} "
                f"dag_trig={dag_triggered} dag_verified={dag_used_verified} "
                f"call_verified={dag_call_verified} dag_fb={dag_fallback} "
                f"dag_hid={dag_solved_hid}/{len(tasks)} dag_all={dag_solved_all}/{len(tasks)} "
                f"planner_parsed={planner_parsed}/{planner_attempted}",
                flush=True,
            )
            return {
                "evidence_schema_version": 2,
                "combination_order": str(args.combination_order),
                "verify_helper_execution_runtime": bool(args.verify_helper_execution_runtime),
                "tasks": len(tasks),
                "flat_valid": flat_valid,
                "flat_solved_hidden": flat_solved_hid,
                "flat_solved_all": flat_solved_all,
                "flat_flex_bok_k": args.stage_k,
                "flat_flex_bok_solved_hidden": flex_solved_hid,
                "flat_flex_bok_solved_all": flex_solved_all,
                "rule_triggered": rule_triggered,
                "rule_solved_hidden": rule_solved_hid,
                "planner_attempted": planner_attempted,
                "planner_parsed": planner_parsed,
                "learned_dag_triggered": dag_triggered,
                "learned_dag_verified_decomposed": dag_used_verified,
                "learned_dag_helper_calls_verified": dag_call_verified,
                "learned_dag_helper_static_present_count": dag_helper_static_present,
                "learned_dag_helper_runtime_executed_count": dag_helper_runtime_executed,
                "learned_dag_helper_runtime_unknown_count": dag_helper_runtime_unknown,
                "learned_dag_fallback_to_flat": dag_fallback,
                "learned_dag_solved_hidden": dag_solved_hid,
                "learned_dag_solved_all": dag_solved_all,
                "learned_dag_hidden_win_ids": dag_win_ids,
                "learned_dag_decomposed_hidden_pass_ids": sorted(dag_decomposed_hid_ids),
                "learned_dag_paired_wins_vs_flat_greedy": sorted(
                    dag_decomposed_hid_ids - flat_ids_hid
                ),
                "learned_dag_paired_wins_vs_flat_flex": sorted(
                    dag_decomposed_hid_ids - flex_ids_hid
                ),
                "learned_dag_vs_flat_regressions": sorted(flat_ids_hid - dag_ids_hid),
                "learned_dag_vs_flex_regressions": sorted(flex_ids_hid - dag_ids_hid),
                "learned_dag_fail_reasons": dag_fail_reasons,
                "learned_dag_attempt_failure_counts": dict(
                    sorted(dag_attempt_failure_counts.items())
                ),
                "learned_dag_task_failure_counts": dict(sorted(dag_task_failure_counts.items())),
                "predicted_topology_hist": topo_hist,
            }

        if args.skip_comp:
            res_comp_pbe = None
            res_comp_nl = None
            res_comp = {"skipped": True}
        elif args.comp_prompt_mode == "both":
            res_comp_pbe = _eval_suite(
                comp_tasks, "CompositionalBench_v1_pbe", is_comp=True, comp_mode="pbe"
            )
            res_comp_nl = _eval_suite(
                comp_tasks, "CompositionalBench_v1_nl", is_comp=True, comp_mode="nl"
            )
            res_comp = res_comp_nl
        else:
            res_comp_pbe = None
            res_comp_nl = None
            res_comp = _eval_suite(
                comp_tasks, "CompositionalBench_v1", is_comp=True, comp_mode=args.comp_prompt_mode
            )
        res_long = (
            {"skipped": True}
            if args.skip_long
            else _eval_suite(long_tasks, "long_gt_48", is_comp=False)
        )
        planner_med_ms = (
            round(float(np.median(stage_planner.timings_ms)), 1)
            if stage_planner is not None and stage_planner.timings_ms
            else 0.0
        )
    finally:
        backend.close()

    results = {
        "schema_version": 2,
        "suite": "learned_dag_and_motifs_v41",
        "backbone": "Qwen3-14B-4bit",
        "head_ckpt": args.head_ckpt.name,
        "layer_split": args.layer_split,
        "stage_k": args.stage_k,
        "max_stage_beam": int(args.max_stage_beam),
        "comp_prompt_mode": args.comp_prompt_mode,
        "allow_planner_unit_cases": bool(args.allow_planner_unit_cases),
        "use_backbone_planner": bool(args.use_backbone_planner),
        "planner_median_ms": planner_med_ms,
        "outliner_ckpt": outliner_ckpt_path.name,
        "outliner_mb": round(outliner_ckpt_path.stat().st_size / 1e6, 2),
        "outliner_params": outliner.param_count(),
        "outliner_val_n": val_n,
        "outliner_val_binary_acc": round(val_bin_ok / max(1, val_n), 4),
        "outliner_val_topo_acc": round(val_topo_ok / max(1, val_n), 4),
        "stitch_motifs_count": len(codec.motifs),
        "stitch_motifs_on_long_gt_48": motif_long_stats,
        "long_gt_48": res_long,
        "compositional_bench_v1": res_comp,
        "compositional_bench_v1_pbe": res_comp_pbe,
        "compositional_bench_v1_nl": res_comp_nl,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
