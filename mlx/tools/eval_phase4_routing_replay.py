#!/usr/bin/env python3
"""Deterministic offline Phase 4 routing replay & group-split conformal calibration report.

Joins the 8 committed `eval_296` result JSONs with `benchmarks/algo_bench_v1/suite.json`
and `benchmarks/results/calibrated_closed_loop_v41_results.json` to emit:
- Deployable pre-decision routing policy comparisons (with double-cost on escalation)
- Separately tagged hindsight ceiling unions (`deployable: false`)
- Hardware/cost profiles keyed by `(device, backend, precision, model_revision, residency)`
- Group-split `SplitConformalGuard` summary over `algo_bench_v1` families and fine-grained
  `(result_type, has_memory)` subgroups (flagging undersized groups as `"insufficient_support"`)
- Committed real decoder-margin reference metrics from `calibrated_closed_loop_v41_results.json`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_PATH = REPO_ROOT / "sdk" / "python"
if str(SDK_PATH) not in sys.path:
    sys.path.insert(0, str(SDK_PATH))

from vectorcompiler.conformal_guard import ConformalFeatures  # noqa: E402
from vectorcompiler.routing_replay import (  # noqa: E402
    build_default_hardware_profiles,
    evaluate_routing_policies,
    extract_pre_decision_features,
    group_split_conformal_summary,
    load_eval_296_runs,
    sanitize_task_for_pre_decision,
    summarize_v41_closed_loop_reference,
)


def _proxy_conformal_features(pre_feat: dict[str, Any]) -> ConformalFeatures:
    """Deterministic pre-decision risk proxy (NOT decoder logit margins).

    Simpler scalar prompts with fewer literals receive higher prior confidence;
    memory/import/helper/literal-heavy prompts receive lower prior confidence.
    """
    complexity = (
        (0.22 if pre_feat["has_memory"] else 0.0)
        + (0.12 if pre_feat["has_imports"] else 0.0)
        + (0.12 if pre_feat["has_helpers"] else 0.0)
        + min(0.24, 0.06 * float(pre_feat["prompt_literal_count"]))
        + min(0.15, 0.03 * float(pre_feat["num_locals"]))
    )
    gate_prob = max(0.05, min(0.95, 0.90 - complexity))
    margin_proxy = max(-2.0, min(12.0, 10.0 - 12.0 * complexity))
    return ConformalFeatures(
        gate_prob=round(gate_prob, 6),
        gate_margin=round(margin_proxy, 6),
        first_token_margin=round(margin_proxy, 6),
        mean_token_margin=round(margin_proxy * 0.9, 6),
    )


def build_phase4_report(
    *,
    results_dir: Path,
    suite_path: Path,
    v41_path: Path,
    min_group_n: int = 15,
    include_v92: bool = False,
) -> dict[str, Any]:
    outcomes, run_meta = load_eval_296_runs(results_dir, include_v92=include_v92)
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    suite_tasks: list[dict[str, Any]] = list(suite.get("tasks", []))
    profiles = build_default_hardware_profiles(run_meta)

    routing = evaluate_routing_policies(
        outcomes=outcomes,
        suite_tasks=suite_tasks,
        profiles=profiles,
        baseline_model="v81_4b_exp_b",
    )

    # Build group-split conformal records strictly from v81_4b_exp_b outcomes on algo_bench_v1.
    family_records: list[dict[str, Any]] = []
    subgroup_records: list[dict[str, Any]] = []
    baseline_out = outcomes["v81_4b_exp_b"]
    for task in sorted(suite_tasks, key=lambda t: str(t.get("id", ""))):
        tid = str(task["id"])
        fam = str(task["family"])
        sanitized = sanitize_task_for_pre_decision(task)
        pre = extract_pre_decision_features(sanitized)
        proxy_feat = _proxy_conformal_features(pre)
        ok = bool(baseline_out[tid])
        family_records.append(
            {
                "group": fam,
                "features": proxy_feat,
                "correct": ok,
            }
        )
        subgroup_records.append(
            {
                "group": f"{pre['result_type']}_mem{int(pre['has_memory'])}",
                "features": proxy_feat,
                "correct": ok,
            }
        )

    family_conformal = group_split_conformal_summary(
        family_records,
        alpha=0.10,
        escalate_alpha=0.05,
        mode="coverage_on_correct",
        min_group_n=min_group_n,
        calibration_source="phase4_algobench_family_group_split",
        seed=0,
        margin_scale=6.0,
    )
    family_conformal["feature_source"] = "offline_replay_pre_decision_proxy_not_decoder_margins"

    # Subgroup calibration checks explicit abstention on small groups (e.g. f32_mem0, i64_mem0).
    subgroup_eval_records: list[dict[str, Any]] = []
    for rec in subgroup_records:
        grp = str(rec["group"])
        # Hold i32_mem0 in calibration and evaluate remaining (including small i64/f32) groups.
        split = "calibration" if grp == "i32_mem0" else "evaluation"
        subgroup_eval_records.append({**rec, "split": split})
    subgroup_conformal = group_split_conformal_summary(
        subgroup_eval_records,
        alpha=0.10,
        escalate_alpha=0.05,
        mode="coverage_on_correct",
        min_group_n=min_group_n,
        calibration_source="phase4_algobench_type_mem_group_split",
        seed=0,
        margin_scale=6.0,
    )
    subgroup_conformal["feature_source"] = "offline_replay_pre_decision_proxy_not_decoder_margins"

    v41_ref = summarize_v41_closed_loop_reference(v41_path)

    return {
        "schema_version": 2,
        "phase": "issue23_phase4_offline_routing_and_group_split_calibration",
        "runs_loaded": sorted(run_meta.keys()),
        "run_metadata": {k: run_meta[k] for k in sorted(run_meta.keys())},
        "hardware_profiles": {k: profiles[k].to_dict() for k in sorted(profiles.keys())},
        "routing_evaluation": routing,
        "group_split_conformal": {
            "by_family": family_conformal,
            "by_result_type_and_memory": subgroup_conformal,
        },
        "calibrated_closed_loop_v41_reference": v41_ref,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "algo_bench_v1" / "suite.json",
    )
    parser.add_argument(
        "--v41-results",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "calibrated_closed_loop_v41_results.json",
    )
    parser.add_argument(
        "--min-group-n",
        type=int,
        default=15,
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "phase4_offline_routing_replay.json",
    )
    parser.add_argument(
        "--include-v92",
        action="store_true",
        default=False,
        help="Include v92_4b_v5_sft and v92_14b_v5_sft (10 runs) instead of the frozen 8-run set.",
    )
    args = parser.parse_args(argv)

    report = build_phase4_report(
        results_dir=args.results_dir,
        suite_path=args.suite,
        v41_path=args.v41_results,
        min_group_n=args.min_group_n,
        include_v92=bool(args.include_v92),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
