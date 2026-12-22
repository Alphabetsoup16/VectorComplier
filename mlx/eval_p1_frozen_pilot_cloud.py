# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7.0",
#   "transformers>=4.49.0,<6.0.0",
#   "safetensors>=0.4.5",
#   "huggingface_hub>=0.28.0",
#   "accelerate>=1.0.0",
#   "numpy>=1.26.0",
# ]
# ///
"""Capped frozen 4B v9.2 pilot for Issue #23 (P0.1/P0.2/P1.1/P1.2).

Strict caps (`FROZEN_PILOT_CAP`):
  - Part A (Real intermediate-trace + bounded structural repair):
    12 development-split checked-i32 `AlgoBench_v1` tasks (never touching
    `research_validation`, `sealed_confirmation`, or `confirmation_v2`), with
    live `ManifoldClient(binary=manifold_bin)` wired in (`mc != None`),
    `allow_structural_edits=True`, full P0.2 funnel telemetry, and 12/12 task reconciliation.
  - Part B (Stage-conditioned synthesis vertical slice):
    2 independent read-only linear-memory families (`above_mean_count_i32`,
    `filter_cap_sum_i32`) with sentinel guards, <= 12 generated stage candidates
    total per task per arm, comparing `flat_greedy`, `flat_bo12`, `fixed_plan_sigs_only`,
    `fixed_plan_neutral_length_matched`, `fixed_plan_checked_behavior` (+ 1 bounded
    recovery inside allowance), plus a diagnostic-only `trusted_upstream` substitution arm.

Supports `--self-test` on pure CPU without `torch` or GPU downloads.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SDK_ROOT = REPO_ROOT / "sdk" / "python"
MLX_ROOT = REPO_ROOT / "mlx"
for _p in (SDK_ROOT, MLX_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_p1a_frozen_cloud import (  # noqa: E402
    ARM_NAMES,
    _eval_cases_pool,
    _paired_vs,
    _sample_k_candidates_gpu,
    evaluate_p1a_task_arms,
)
from vectorcompiler.client import ManifoldClient, ManifoldError  # noqa: E402
from vectorcompiler.helper_library import (  # noqa: E402
    compute_ir_sha256,
    inspect_helper_execution,
)
from vectorcompiler.p2_decision_gate import build_frozen_group_splits  # noqa: E402
from vectorcompiler.stage_conditioned import (  # noqa: E402
    FROZEN_PILOT_CAP,
    StageConditioningPacket,
    _above_mean_family,
    _eval_guarded_cases,
    _filter_cap_sum_family,
    _link_helper_root,
    build_neutral_length_matched_packet,
)

PILOT_DEV_TASK_IDS: tuple[str, ...] = (
    "algo_math_15_sum_cubes_2",
    "algo_math_19_piecewise_bonus",
    "algo_u8_07_find_zero_u8",
    "algo_u8_10_sum_even_indices",
    "algo_u8_13_inplace_prefix_xor",
    "algo_u8_14_inplace_reverse_u8",
    "algo_u8_19_slice_total_bits_u8",
    "algo_comp_02_helper_filter_odd_sum",
    "algo_comp_03_helper_3stage_chain",
    "algo_comp_05_helper_fold_mix2",
    "algo_comp_06_helper_branch_sel",
    "algo_comp_07_helper_norm2_3args",
)


def _select_pilot_dev_tasks(suite_path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Select the exact 12 development-split tasks and assert zero val/sealed leakage."""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    splits = build_frozen_group_splits(algo_suite_path=suite_path)
    fam_to_split: dict[str, str] = {}
    for split_name in ("development", "research_validation", "sealed_confirmation"):
        for fam in splits[split_name]["algo_families"]:
            fam_to_split[fam] = split_name

    by_id = {str(t["id"]): t for t in suite["tasks"]}
    selected: list[dict[str, Any]] = []
    for tid in PILOT_DEV_TASK_IDS:
        t = by_id[tid]
        fam = str(t.get("family", ""))
        sp = fam_to_split.get(fam, "unknown")
        if sp != "development":
            raise ValueError(
                f"Pilot isolation violation: {tid} is in split {sp!r}, not development"
            )
        selected.append(t)
    assert len(selected) <= int(FROZEN_PILOT_CAP["max_dev_tasks"])
    return selected, fam_to_split


def _mean_expect(vals: list[int]) -> int:
    if not vals:
        return 0
    s = sum(vals)
    q = abs(s) // len(vals)
    return -q if s < 0 else q


def _build_p11_pilot_specs() -> list[dict[str, Any]]:
    """Build the 2 independent P1.1 vertical-slice families with compact stage prompts."""
    am = _above_mean_family()
    fc = _filter_cap_sum_family()
    return [
        {
            "family_id": am["family_id"],
            "flat_task": {
                "prompt": (
                    "Read-only i32 slice (ptr, len): return count of elements > trunc-toward-zero "
                    "integer mean (0 if empty)."
                ),
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32", "i32", "i32"],
                "has_memory": True,
                "memory_pages": 1,
                "helpers": [],
                "imports": [],
            },
            "stage0_task": {
                "prompt": (
                    "Read-only i32 slice (ptr, len): return integer mean truncated toward zero "
                    "(0 if len <= 0)."
                ),
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32"],
                "has_memory": True,
                "memory_pages": 1,
                "helpers": [],
                "imports": [],
            },
            "stage0_public_cases": [
                {
                    "args": c["args"],
                    "memory_hex": c["memory_hex"],
                    "expect": _mean_expect(c["raw_values"]),
                }
                for c in am["public_cases"]
            ],
            "stage1_base_prompt": (
                "Read-only i32 slice (ptr, len) with helper0(ptr,len)->i32: call helper0 for "
                "threshold and count elements > threshold."
            ),
            "stage1_param_types": ["i32", "i32"],
            "stage1_locals": ["i32", "i32", "i32"],
            "stage1_has_memory": True,
            "trusted_upstream": am["upstream_ok"],
            "public_cases": am["public_cases"],
            "hidden_cases": am["hidden_cases"],
            "guaranteed_properties": ("ro_slice", "empty->0", "trunc0"),
        },
        {
            "family_id": fc["family_id"],
            "flat_task": {
                "prompt": (
                    "Read-only i32 slice (ptr, len, thr, cap): sum min(val, cap) for elements "
                    "> thr (0 if empty)."
                ),
                "param_types": ["i32", "i32", "i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32", "i32"],
                "has_memory": True,
                "memory_pages": 1,
                "helpers": [],
                "imports": [],
            },
            "stage0_task": {
                "prompt": "Given i32 (val, thr, cap), return min(val, cap) if val > thr else 0.",
                "param_types": ["i32", "i32", "i32"],
                "result_type": "i32",
                "locals": [],
                "has_memory": False,
                "memory_pages": None,
                "helpers": [],
                "imports": [],
            },
            "stage0_public_cases": [
                {"args": [12, 3, 8], "expect": 8},
                {"args": [5, 3, 8], "expect": 5},
                {"args": [2, 3, 8], "expect": 0},
                {"args": [-5, 0, 6], "expect": 0},
            ],
            "stage1_base_prompt": (
                "Read-only i32 slice (ptr, len, thr, cap) with helper0(val,thr,cap)->i32: "
                "sum helper0(val, thr, cap) over slice."
            ),
            "stage1_param_types": ["i32", "i32", "i32", "i32"],
            "stage1_locals": ["i32", "i32", "i32"],
            "stage1_has_memory": True,
            "trusted_upstream": fc["upstream_ok"],
            "public_cases": fc["public_cases"],
            "hidden_cases": fc["hidden_cases"],
            "guaranteed_properties": ("pure", "min_if_gt_else_0"),
        },
    ]


def _observe_upstream_public(
    mc: ManifoldClient,
    upstream_ir: dict[str, Any],
    stage0_cases: list[dict[str, Any]],
) -> tuple[int, tuple[dict[str, Any], ...]]:
    """Run an upstream candidate on public stage-0 cases only; return (passed, observations)."""
    passed = 0
    obs: list[dict[str, Any]] = []
    run_ir = copy.deepcopy(upstream_ir)
    run_ir["export_name"] = "run"
    for c in stage0_cases:
        try:
            res = mc.run(
                args=[int(a) for a in c["args"]],
                ir=run_ir,
                memory_hex=c.get("memory_hex"),
                fuel=50_000,
            )
        except ManifoldError:
            continue
        ok = bool(res.get("ok")) and not bool(res.get("trapped"))
        out_val = int(res["result_i32"]) if ok and res.get("result_i32") is not None else None
        if ok and out_val == c["expect"]:
            passed += 1
        if len(obs) < 2 and out_val is not None:
            obs.append({"args": list(c["args"]), "out": out_val})
    return passed, tuple(obs)


def _prepare_optional_manifold_bin(data_dir: Path, bin_subdir: str) -> Path | None:
    sub = data_dir / bin_subdir
    for name in ("manifold", "manifold-linux-x86_64"):
        cand = sub / name
        if cand.is_file():
            dst = Path("/tmp/manifold")
            if cand.resolve() != dst.resolve():
                shutil.copy2(cand, dst)
            dst.chmod(0o755)
            return dst
    return None


def _run_self_test(binary: Path | None = None) -> None:
    suite_path = REPO_ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"
    tasks, fam_to_split = _select_pilot_dev_tasks(suite_path)
    assert len(tasks) == 12
    assert all(fam_to_split[str(t["family"])] == "development" for t in tasks)
    specs = _build_p11_pilot_specs()
    assert len(specs) == 2
    with ManifoldClient(binary=binary) as mc:
        for sp in specs:
            p0, obs = _observe_upstream_public(
                mc, sp["trusted_upstream"], sp["stage0_public_cases"]
            )
            assert p0 == len(sp["stage0_public_cases"])
            assert len(obs) == 2
            pkt = StageConditioningPacket(
                upstream_stage_name="helper0",
                upstream_semantic_id=compute_ir_sha256(sp["trusted_upstream"])[:16],
                param_types=tuple(sp["stage0_task"]["param_types"]),
                result_type=str(sp["stage0_task"]["result_type"]),
                effect_class="mem_read" if sp["stage0_task"]["has_memory"] else "pure",
                guaranteed_properties=sp["guaranteed_properties"],
                observed_public_examples=obs,
            )
            neutral = build_neutral_length_matched_packet(pkt)
            assert (
                abs(len(neutral.render_prompt_fragment()) - len(pkt.render_prompt_fragment())) <= 1
            )
    print(
        f"eval_p1_frozen_pilot_cloud self-test PASSED (dev_tasks={len(tasks)}, p11_families={len(specs)})."
    )


def _run_gpu_pilot(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import train_v40_sft_cloud as sft_mod
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sft_mod._configure_ir_vocab(args.ir_vocab_version)
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifold_bin = Path("/tmp/manifold")
    src_bin = sft_mod._resolve_manifold_bin(args.data_dir, args.native_bin_subdir)
    shutil.copy2(src_bin, manifold_bin)
    manifold_bin.chmod(0o755)
    if not args.disable_native_accel:
        sft_mod._maybe_install_vc_py_wheel(args.data_dir, bin_subdir=args.native_bin_subdir)

    pool = sft_mod._ManifoldPool(
        manifold_bin, n_mask=2, n_exec=4, prefer_native=not args.disable_native_accel
    )
    tracer_mc = ManifoldClient(binary=manifold_bin)

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.backbone)
        model = AutoModelForCausalLM.from_pretrained(
            args.backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        head = sft_mod._DepthAwareNativeHead(
            model,
            layer_split=args.layer_split,
            rank=32,
            alpha=64.0,
            num_think=8,
            use_ckpt=False,
            device=device,
            act_dtype=torch.bfloat16,
        )
        ckpt_path = Path(
            hf_hub_download(
                repo_id=args.hf_model_repo,
                filename=args.hf_ckpt_path,
                token=os.environ.get("HF_TOKEN"),
            )
        )
        head.load_mlx_compatible_safetensors(ckpt_path)
        head.eval()

        # =====================================================================
        # PART A: Capped 12-task development-split real intermediate-trace pilot
        # =====================================================================
        suite_path = REPO_ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"
        dev_tasks, fam_to_split = _select_pilot_dev_tasks(suite_path)
        fmt_prompts = [sft_mod._format_prompt_for_active_ir(t) for t in dev_tasks]
        h_list = sft_mod._cache_hidden_states(
            model, tokenizer, fmt_prompts, args.layer_split, device
        )

        def _eval_pub(mod: dict[str, Any] | None, cases: Any) -> dict[str, Any]:
            return _eval_cases_pool(pool, mod, list(cases))

        def _eval_hid(mod: dict[str, Any] | None, cases: Any) -> bool:
            return bool(pool.eval_cases_detailed(mod, list(cases)).get("all_passed", False))

        arm_pub: dict[str, dict[str, bool]] = {a: {} for a in ARM_NAMES}
        arm_hid: dict[str, dict[str, bool]] = {a: {} for a in ARM_NAMES}
        arm_edits: dict[str, int] = defaultdict(int)
        arm_rep_pub: dict[str, int] = defaultdict(int)
        arm_wa: dict[str, int] = defaultdict(int)
        arm_funnel: dict[str, dict[str, Any]] = {
            a: {
                "eligible": 0,
                "attempted": 0,
                "captured": 0,
                "fidelity_passed": 0,
                "aligned": 0,
                "ranking_changed": 0,
                "edit_attempted": 0,
                "public_pass": 0,
                "hidden_score": 0,
                "trace_calls": 0,
                "verifier_calls": 0,
                "peak_trace_bytes": 0,
                "skip_reasons": defaultdict(int),
            }
            for a in ARM_NAMES
        }
        all_task_records: list[dict[str, Any]] = []

        for idx, task in enumerate(dev_tasks):
            tid = str(task["id"])
            pub_cases = list(task.get("public_cases") or [])
            scored_12: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []

            def _rec(
                mod: dict[str, Any] | None,
                _pub: list[dict[str, Any]] = pub_cases,
                _sc: list[tuple[dict[str, Any] | None, dict[str, Any]]] = scored_12,
            ) -> bool:
                ev = _eval_pub(mod, _pub)
                _sc.append((mod, ev))
                return bool(ev["all_passed"])

            _sample_k_candidates_gpu(
                head,
                h_list[idx].unsqueeze(0),
                sft_mod._row_sig_id(task),
                task,
                pool,
                vocab_names=sft_mod.ACTIVE_VOCAB_NAMES,
                max_seq_len=sft_mod.MAX_SEQ_LEN,
                k=12,
                seed=44 + idx * 17,
                stop_fn=_rec,
            )
            t_rec = evaluate_p1a_task_arms(
                task,
                scored_12,
                _eval_pub,
                _eval_hid,
                fam_to_split=fam_to_split,
                mc=tracer_mc,
                allow_structural_edits=True,
            )
            all_task_records.append(t_rec)

            for a_name in ARM_NAMES:
                pub_ok = bool(t_rec["public_status"][a_name])
                hid_ok = bool(t_rec["hidden_status"][a_name])
                arm_pub[a_name][tid] = pub_ok
                arm_hid[a_name][tid] = hid_ok
                if pub_ok and not hid_ok:
                    arm_wa[a_name] += 1
                af = arm_funnel[a_name]
                if pub_ok:
                    af["public_pass"] += 1
                if hid_ok:
                    af["hidden_score"] += 1
                if a_name in t_rec["arm_results"]:
                    ar = t_rec["arm_results"][a_name]
                    arm_edits[a_name] += int(ar["edits_tried"])
                    base_ref = "flat_bo12" if a_name == "bo12_plus_6_trace" else "flat_bo8"
                    if pub_ok and not t_rec["public_status"][base_ref]:
                        arm_rep_pub[a_name] += 1
                    fn = ar["funnel"]
                    for bk in (
                        "eligible",
                        "attempted",
                        "captured",
                        "fidelity_passed",
                        "aligned",
                        "ranking_changed",
                        "edit_attempted",
                    ):
                        if fn.get(bk):
                            af[bk] += 1
                    af["trace_calls"] += int(fn.get("trace_calls", 0))
                    af["verifier_calls"] += int(fn.get("verifier_calls", 0))
                    af["peak_trace_bytes"] = max(
                        af["peak_trace_bytes"], int(fn.get("peak_trace_bytes", 0))
                    )
                    sr = str(fn.get("skip_reason") or "")
                    if sr:
                        af["skip_reasons"][sr] += 1

            print(
                f"  [partA] {idx + 1}/{len(dev_tasks)} {tid}: "
                f"bo12={t_rec['hidden_status']['flat_bo12']} "
                f"fc4={t_rec['hidden_status']['equal_budget_bo8_plus_4_failure_class']} "
                f"tr4={t_rec['hidden_status']['equal_budget_bo8_plus_4_trace']} "
                f"tr4_fid={t_rec['arm_results']['equal_budget_bo8_plus_4_trace']['funnel']['fidelity_passed']} "
                f"tr4_rank_chg={t_rec['arm_results']['equal_budget_bo8_plus_4_trace']['funnel']['ranking_changed']}",
                flush=True,
            )

        part_a_summary: dict[str, Any] = {}
        for a_name in ARM_NAMES:
            af = dict(arm_funnel[a_name])
            af["skip_reasons"] = dict(sorted(af["skip_reasons"].items()))
            part_a_summary[a_name] = {
                "total": len(dev_tasks),
                "public_solved": sum(arm_pub[a_name].values()),
                "hidden_solved": sum(arm_hid[a_name].values()),
                "new_wrong_accepts": arm_wa[a_name],
                "total_edits_tried": arm_edits[a_name],
                "public_repairs_succeeded": arm_rep_pub[a_name],
                "funnel": af,
                "paired_vs_flat_bo12": _paired_vs(arm_hid[a_name], arm_hid["flat_bo12"]),
                "paired_vs_flat_bo8": _paired_vs(arm_hid[a_name], arm_hid["flat_bo8"]),
            }

        # =====================================================================
        # PART B: Capped frozen 4B v9.2 P1.1 stage-conditioned vertical slice
        # =====================================================================
        p11_specs = _build_p11_pilot_specs()
        p11_results: list[dict[str, Any]] = []

        def _gen_cands(task_dict: dict[str, Any], k: int, seed: int) -> list[dict[str, Any] | None]:
            p_fmt = sft_mod._format_prompt_for_active_ir(task_dict)
            h_s = sft_mod._cache_hidden_states(model, tokenizer, [p_fmt], args.layer_split, device)[
                0
            ]
            return _sample_k_candidates_gpu(
                head,
                h_s.unsqueeze(0),
                sft_mod._row_sig_id(task_dict),
                task_dict,
                pool,
                vocab_names=sft_mod.ACTIVE_VOCAB_NAMES,
                max_seq_len=sft_mod.MAX_SEQ_LEN,
                k=k,
                seed=seed,
            )

        for f_idx, sp in enumerate(p11_specs):
            pub_cases = sp["public_cases"]
            hid_cases = sp["hidden_cases"]

            # 1. Flat controls (`flat_greedy` k=1, `flat_bo12` k=12).
            flat_12 = _gen_cands(sp["flat_task"], k=12, seed=900 + f_idx * 31)
            flat_g_pub, _, flat_g_sent = (
                _eval_guarded_cases(tracer_mc, flat_12[0], pub_cases)
                if isinstance(flat_12[0], dict)
                else (False, 0, True)
            )
            flat_g_hid, _, _ = (
                _eval_guarded_cases(tracer_mc, flat_12[0], hid_cases)
                if isinstance(flat_12[0], dict)
                else (False, 0, True)
            )
            best_f12 = flat_12[0]
            best_f12_sc = -1
            for cm in flat_12:
                if not isinstance(cm, dict):
                    continue
                _ok, _p, _s = _eval_guarded_cases(tracer_mc, cm, pub_cases)
                if _p > best_f12_sc:
                    best_f12_sc = _p
                    best_f12 = cm
            f12_pub, _, f12_sent = (
                _eval_guarded_cases(tracer_mc, best_f12, pub_cases)
                if isinstance(best_f12, dict)
                else (False, 0, True)
            )
            f12_hid, _, _ = (
                _eval_guarded_cases(tracer_mc, best_f12, hid_cases)
                if isinstance(best_f12, dict)
                else (False, 0, True)
            )

            # 2. Construct stage-0 upstream beam (k=4, keep best public candidate held FIXED!).
            s0_cands = _gen_cands(sp["stage0_task"], k=4, seed=950 + f_idx * 31)
            s0_scored: list[tuple[int, dict[str, Any], tuple[dict[str, Any], ...]]] = []
            for cm in s0_cands:
                if not isinstance(cm, dict):
                    continue
                p0, obs0 = _observe_upstream_public(tracer_mc, cm, sp["stage0_public_cases"])
                s0_scored.append((p0, cm, obs0))
            s0_scored.sort(key=lambda x: x[0], reverse=True)
            pred_up_pass, pred_up_ir, pred_up_obs = (
                s0_scored[0] if s0_scored else (0, sp["trusted_upstream"], ())
            )
            pred_up_valid = bool(s0_scored)

            def _eval_downstream_variants(
                spec_item: dict[str, Any],
                upstream_ir: dict[str, Any],
                obs_ex: tuple[dict[str, Any], ...],
                *,
                upstream_cands_charged: int,
                seed_base: int,
            ) -> dict[str, Any]:
                s_pub = spec_item["public_cases"]
                s_hid = spec_item["hidden_cases"]
                h_fn = copy.deepcopy(upstream_ir["func"])
                pkt_beh = StageConditioningPacket(
                    upstream_stage_name="helper0",
                    upstream_semantic_id=compute_ir_sha256(upstream_ir)[:16],
                    param_types=tuple(h_fn["sig"]["params"]),
                    result_type=str(h_fn["sig"]["results"][0]),
                    effect_class="mem_read" if spec_item["stage0_task"]["has_memory"] else "pure",
                    guaranteed_properties=spec_item["guaranteed_properties"],
                    observed_public_examples=obs_ex,
                )
                pkt_neu = build_neutral_length_matched_packet(pkt_beh)
                variants = {
                    "fixed_plan_sigs_only": ("", 4),
                    "fixed_plan_neutral_length_matched": (pkt_neu.render_prompt_fragment(), 4),
                    "fixed_plan_checked_behavior": (pkt_beh.render_prompt_fragment(), 4),
                }
                v_out: dict[str, Any] = {}
                for vname, (extra_ctx, k_down) in variants.items():
                    prompt_s = (
                        f"{spec_item['stage1_base_prompt']} Context: {extra_ctx}"
                        if extra_ctx
                        else spec_item["stage1_base_prompt"]
                    )
                    s1_task = {
                        "prompt": prompt_s,
                        "param_types": spec_item["stage1_param_types"],
                        "result_type": "i32",
                        "locals": spec_item["stage1_locals"],
                        "has_memory": spec_item["stage1_has_memory"],
                        "memory_pages": 1,
                        "helpers": [h_fn],
                        "imports": [],
                    }
                    k_eff = min(k_down, max(1, 12 - upstream_cands_charged))
                    d_cands = _gen_cands(s1_task, k=k_eff, seed=seed_base)
                    best_linked: dict[str, Any] | None = None
                    best_p_cnt = -1
                    best_p_ok = False
                    best_sent = True
                    for d_ir in d_cands:
                        if not isinstance(d_ir, dict):
                            continue
                        linked = _link_helper_root(upstream_ir, d_ir, memory_pages=1)
                        p_ok, p_cnt, p_sent = _eval_guarded_cases(tracer_mc, linked, s_pub)
                        if p_cnt > best_p_cnt or (p_ok and not best_p_ok):
                            best_p_cnt = p_cnt
                            best_p_ok = p_ok
                            best_sent = p_sent
                            best_linked = linked
                    recoveries = 0
                    extra_cands = 0
                    if (
                        vname == "fixed_plan_checked_behavior"
                        and not best_p_ok
                        and (upstream_cands_charged + k_eff + 4) <= 12
                    ):
                        recoveries = 1
                        extra_cands = 4
                        rec_cands = _gen_cands(s1_task, k=4, seed=seed_base + 77)
                        for d_ir in rec_cands:
                            if not isinstance(d_ir, dict):
                                continue
                            linked = _link_helper_root(upstream_ir, d_ir, memory_pages=1)
                            p_ok, p_cnt, p_sent = _eval_guarded_cases(tracer_mc, linked, s_pub)
                            if p_cnt > best_p_cnt or (p_ok and not best_p_ok):
                                best_p_cnt = p_cnt
                                best_p_ok = p_ok
                                best_sent = p_sent
                                best_linked = linked

                    hid_ok = False
                    hid_sent = True
                    exec_info: dict[str, Any] = {
                        "execution_status": "not_executed",
                        "output_sensitivity": "not_tested",
                    }
                    if best_linked is not None:
                        hid_ok, _, hid_sent = _eval_guarded_cases(tracer_mc, best_linked, s_hid)
                        exec_info = inspect_helper_execution(
                            tracer_mc,
                            best_linked,
                            s_pub,
                            helper_func_index=0,
                            fuel=50_000,
                            check_output_sensitivity=True,
                            require_orig_pass=False,
                        )
                    v_out[vname] = {
                        "candidates_charged": upstream_cands_charged + k_eff + extra_cands,
                        "recoveries_used": recoveries,
                        "added_context_chars": len(extra_ctx),
                        "public_passed": best_p_ok,
                        "public_passed_count": max(0, best_p_cnt),
                        "public_total": len(s_pub),
                        "hidden_passed": hid_ok,
                        "sentinels_intact": bool(best_sent and hid_sent),
                        "helper_execution_status": exec_info.get("execution_status"),
                        "output_sensitivity": exec_info.get("output_sensitivity"),
                        "genuine_composition_win": bool(
                            hid_ok
                            and exec_info.get("execution_status")
                            in ("executed_all_cases", "executed_some_cases")
                            and exec_info.get("output_sensitivity") == "output_sensitive"
                        ),
                    }
                return v_out

            deployable_arms = _eval_downstream_variants(
                sp,
                pred_up_ir,
                pred_up_obs,
                upstream_cands_charged=4,
                seed_base=1100 + f_idx * 41,
            )
            _t0_p, t0_obs = _observe_upstream_public(
                tracer_mc, sp["trusted_upstream"], sp["stage0_public_cases"]
            )
            diag_trusted_up = _eval_downstream_variants(
                sp,
                sp["trusted_upstream"],
                t0_obs,
                upstream_cands_charged=0,
                seed_base=1300 + f_idx * 41,
            )
            p11_results.append(
                {
                    "family_id": sp["family_id"],
                    "flat_greedy": {
                        "candidates_charged": 1,
                        "public_passed": flat_g_pub,
                        "hidden_passed": flat_g_hid,
                        "sentinels_intact": flat_g_sent,
                    },
                    "flat_bo12": {
                        "candidates_charged": 12,
                        "public_passed": f12_pub,
                        "hidden_passed": f12_hid,
                        "sentinels_intact": f12_sent,
                    },
                    "stage0_predicted_valid": pred_up_valid,
                    "stage0_predicted_public_passed": pred_up_pass,
                    "stage0_public_total": len(sp["stage0_public_cases"]),
                    "deployable_arms": deployable_arms,
                    "diagnostic_only_trusted_upstream_arms": diag_trusted_up,
                }
            )
            print(
                f"  [partB] {sp['family_id']}: flat_bo12={f12_hid} "
                f"s0={pred_up_pass}/{len(sp['stage0_public_cases'])} "
                f"beh={deployable_arms['fixed_plan_checked_behavior']['hidden_passed']} "
                f"diag_trusted_beh={diag_trusted_up['fixed_plan_checked_behavior']['hidden_passed']}",
                flush=True,
            )

        result: dict[str, Any] = {
            "protocol_version": "research_v1",
            "evaluation": "issue23_p1_frozen_4b_v92_capped_pilot",
            "backbone": args.backbone,
            "layer_split": args.layer_split,
            "checkpoint_path": args.hf_ckpt_path,
            "ir_vocab_version": sft_mod.ACTIVE_IR_VOCAB_VERSION,
            "vocab_size": sft_mod.ACTIVE_VOCAB_SIZE,
            "pilot_cap": {**FROZEN_PILOT_CAP, "launched": True},
            "part_a_dev12_trace_repair": {
                "split": "development",
                "task_ids": list(PILOT_DEV_TASK_IDS),
                "trace_enabled": True,
                "allow_structural_edits": True,
                "summary": part_a_summary,
                "all_task_records": all_task_records,
            },
            "part_b_p11_stage_conditioned": {
                "families": p11_results,
            },
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }
        out_path = Path("/tmp") / Path(args.hf_results_path).name
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        token_u = os.environ.get("HF_TOKEN")
        if token_u and args.hf_results_repo and args.hf_results_path:
            HfApi(token=token_u).upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=args.hf_results_path,
                repo_id=args.hf_results_repo,
                repo_type="dataset",
                commit_message="feat(issue-23): capped frozen 4B v9.2 trace-repair + P1.1 pilot results",
            )
            print(
                f"  [results-upload] -> {args.hf_results_repo}/{args.hf_results_path}", flush=True
            )
        return result
    finally:
        tracer_mc.close()
        pool.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", default="Qwen/Qwen3-4B")
    parser.add_argument("--layer-split", type=int, default=18)
    parser.add_argument("--ir-vocab-version", choices=["v4", "v5"], default="v5")
    parser.add_argument("--hf-model-repo", default="swolf616/vectorcompiler-v13")
    parser.add_argument("--hf-ckpt-path", default="qwen3_4b_v92_v5_sft.safetensors")
    parser.add_argument("--hf-results-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument(
        "--hf-results-path", default="research_v1/p1_frozen_4b_v92_capped_pilot_results.json"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("/vcdata"))
    parser.add_argument("--native-bin-subdir", default="bin_v90")
    parser.add_argument("--disable-native-accel", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-first", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test(binary=_prepare_optional_manifold_bin(args.data_dir, args.native_bin_subdir))
        return 0
    if args.self_test_first:
        _run_self_test(binary=_prepare_optional_manifold_bin(args.data_dir, args.native_bin_subdir))
    _run_gpu_pilot(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
