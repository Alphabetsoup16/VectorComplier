"""Tests for Issue #23 Phase 4: Offline Routing Replay & Group-Split Calibration."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from vectorcompiler.conformal_guard import ConformalFeatures
from vectorcompiler.routing_replay import (
    ALLOWED_PRE_DECISION_FEATURES,
    FORBIDDEN_DECISION_KEYS,
    HardwareProfile,
    audit_literal_extraction_methods,
    build_default_hardware_profiles,
    evaluate_routing_policies,
    extract_pre_decision_features,
    group_split_conformal_summary,
    load_eval_296_runs,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
SUITE_PATH = REPO_ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"
PHASE4_JSON = RESULTS_DIR / "phase4_offline_routing_replay.json"
EVAL_TOOL = REPO_ROOT / "mlx" / "tools" / "eval_phase4_routing_replay.py"


@pytest.mark.parametrize("bad_key", sorted(FORBIDDEN_DECISION_KEYS))
def test_anti_leakage_rejects_every_forbidden_key(bad_key: str) -> None:
    task = {
        "memory_pages": None,
        "param_types": ["i32"],
        "locals": [],
        "result_type": "i32",
        "prompt": "Add 1 to x.",
        "imports": [],
        "helpers": [],
        bad_key: "leaked",
    }
    with pytest.raises(ValueError, match="Anti-leakage violation"):
        extract_pre_decision_features(task)


def test_extract_pre_decision_features_returns_exact_allowed_set() -> None:
    feat = extract_pre_decision_features(
        {
            "memory_pages": 1,
            "param_types": ["i32", "i32"],
            "locals": ["i32"],
            "result_type": "i32",
            "prompt": "Sum values >= 10 with step -2.",
            "imports": [{"module": "std.math", "name": "gcd"}],
            "helpers": [],
        }
    )
    assert set(feat.keys()) == ALLOWED_PRE_DECISION_FEATURES
    assert feat["has_memory"] is True
    assert feat["num_params"] == 2
    assert feat["num_locals"] == 1
    assert feat["result_type"] == "i32"
    assert feat["prompt_literal_count"] == 2
    assert feat["has_imports"] is True
    assert feat["has_helpers"] is False


def test_escalation_double_cost_and_hindsight_separation() -> None:
    outcomes, meta = load_eval_296_runs(RESULTS_DIR)
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    profiles = build_default_hardware_profiles(meta)
    assert isinstance(profiles["v81_4b_exp_b"], HardwareProfile)
    assert profiles["v81_4b_exp_b"].key() == (
        "cuda_single_gpu",
        "torch_eager_sdpa",
        "bf16_base_fp32_adapter",
        "v81_4b_exp_b",
        "resident",
    )

    rep = evaluate_routing_policies(
        outcomes=outcomes,
        suite_tasks=suite["tasks"],
        profiles=profiles,
        baseline_model="v81_4b_exp_b",
    )

    by_name = {p["name"]: p for p in rep["deployable_policies"]}
    assert set(by_name.keys()) == {
        "fixed_4b_v81b",
        "fixed_4b_v90_v5",
        "fixed_14b_v81b",
        "pre_decision_escalate_mem_or_multi_param",
        "direct_select_mem_or_multi_param_to_14b",
        "pre_decision_escalate_literals_to_v90",
        "direct_select_literals_to_v90",
    }
    for pol in by_name.values():
        assert pol["deployable"] is True
        assert pol["kind"] == "deployable_pre_decision_policy"

    # Direct selection must reproduce the literal-escalation policy task-for-task with 108 fewer calls.
    eq = rep["direct_vs_escalation_equivalence"]
    assert eq["all_tasks_equal"] is True
    assert eq["escalation_model_calls"] == 268
    assert eq["direct_model_calls"] == 160
    assert eq["calls_saved"] == 108
    assert eq["calls_saved_pct"] == pytest.approx(40.3, abs=0.05)
    assert by_name["direct_select_literals_to_v90"]["solved"] == 91
    assert by_name["direct_select_literals_to_v90"]["model_calls"] == 160
    assert by_name["pre_decision_escalate_literals_to_v90"]["solved"] == 91
    assert by_name["pre_decision_escalate_literals_to_v90"]["model_calls"] == 268

    # Post-inference escalation controls must be segregated from deployable policies.
    post_esc = rep["post_inference_escalation_controls"]
    assert len(post_esc) == 2
    for ctrl in post_esc:
        assert ctrl["deployable"] is False
        assert ctrl["kind"] == "offline_post_inference_escalation_verifier_oracle"
        assert "proxy" in ctrl["caveat"].lower()

    # Double-cost check on escalation to 14B: total = n*cost_4b + n_esc*cost_14b!
    esc_14b = by_name["pre_decision_escalate_mem_or_multi_param"]
    n_total = esc_14b["total"]
    n_esc = esc_14b["escalations"]
    assert n_total == 160
    assert n_esc > 0
    expected_cost = (
        n_total * profiles["v81_4b_exp_b"].cost_per_call_usd
        + n_esc * profiles["v81_14b_exp_b"].cost_per_call_usd
    )
    assert esc_14b["total_cost_usd"] == pytest.approx(expected_cost, abs=1e-6)
    # Escalation must also charge BOTH decode latencies!
    expected_decode = n_total * (profiles["v81_4b_exp_b"].decode_p50_ms or 0.0) + n_esc * (
        profiles["v81_14b_exp_b"].decode_p50_ms or 0.0
    )
    assert esc_14b["decode_ms_complete"] is True
    assert esc_14b["measured_decode_ms_total"] == pytest.approx(expected_decode, abs=1e-2)

    # Double-cost check on escalation to v90 (and missing v90 decode latency stays None!).
    esc_v90 = by_name["pre_decision_escalate_literals_to_v90"]
    expected_v90_cost = (
        esc_v90["total"] * profiles["v81_4b_exp_b"].cost_per_call_usd
        + esc_v90["escalations"] * profiles["v90_4b_v5_pilot_sft"].cost_per_call_usd
    )
    assert esc_v90["total_cost_usd"] == pytest.approx(expected_v90_cost, abs=1e-6)
    assert esc_v90["decode_ms_complete"] is False
    assert esc_v90["measured_decode_ms_total"] is None

    # Hindsight ceilings must be tagged non-deployable with exact committed union counts.
    hc = rep["hindsight_ceilings"]
    for entry in hc.values():
        assert entry["deployable"] is False
        assert entry["kind"] == "hindsight_ceiling_only"
    assert hc["4b_v81b_or_14b_v81b"]["eval_296_solved"] == 225
    assert hc["4b_v81b_or_4b_v90"]["eval_296_solved"] == 208
    assert hc["all_8_union"]["eval_296_solved"] == 234


def test_group_split_conformal_abstains_on_undersized_groups() -> None:
    records = []
    # Calibration group (n=20)
    for i in range(20):
        records.append(
            {
                "group": "cal_grp",
                "split": "calibration",
                "features": ConformalFeatures(
                    gate_prob=0.90 if i < 16 else 0.40,
                    first_token_margin=8.0 if i < 16 else 1.0,
                    mean_token_margin=7.5 if i < 16 else 0.8,
                ),
                "correct": i < 16,
            }
        )
    # Well-supported eval group (n=20 >= 15)
    for i in range(20):
        records.append(
            {
                "group": "big_eval",
                "split": "evaluation",
                "features": ConformalFeatures(
                    gate_prob=0.92 if i < 15 else 0.30,
                    first_token_margin=9.0 if i < 15 else 0.5,
                    mean_token_margin=8.0 if i < 15 else 0.5,
                ),
                "correct": i < 15,
            }
        )
    # Undersized eval group (n=6 < 15) -> must abstain with insufficient_support!
    for i in range(6):
        records.append(
            {
                "group": "tiny_eval",
                "split": "evaluation",
                "features": ConformalFeatures(
                    gate_prob=0.95,
                    first_token_margin=10.0,
                    mean_token_margin=9.0,
                ),
                "correct": i < 5,
            }
        )

    summary = group_split_conformal_summary(
        records,
        alpha=0.10,
        escalate_alpha=0.05,
        min_group_n=15,
    )
    assert summary["by_group"]["big_eval"]["status"] == "ok"
    assert summary["by_group"]["big_eval"]["abstained_due_to_support"] is False
    assert summary["by_group"]["tiny_eval"]["status"] == "insufficient_support"
    assert summary["by_group"]["tiny_eval"]["abstained_due_to_support"] is True
    assert summary["by_group"]["tiny_eval"]["accepted"] == 0
    assert summary["by_group"]["tiny_eval"]["abstained"] == 6
    assert summary["insufficient_support_groups"] == ["tiny_eval"]

    # Automatic group-disjoint split must have zero overlap between cal and eval groups.
    auto_records = [
        {
            "group": f"g{g}",
            "features": ConformalFeatures(
                gate_prob=0.88 if i % 2 == 0 else 0.45,
                first_token_margin=6.0 if i % 2 == 0 else 1.5,
                mean_token_margin=5.5 if i % 2 == 0 else 1.2,
            ),
            "correct": i % 2 == 0,
        }
        for g in range(6)
        for i in range(16)
    ]
    auto_sum = group_split_conformal_summary(auto_records, min_group_n=15, seed=3)
    cal_g = set(auto_sum["splits"]["calibration_groups"])
    eval_g = set(auto_sum["splits"]["evaluation_groups"])
    assert not (cal_g & eval_g)


def test_eval_phase4_cli_output_is_deterministic_and_matches_committed_json() -> None:
    assert PHASE4_JSON.exists(), "committed phase4_offline_routing_replay.json missing"
    committed = PHASE4_JSON.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmpd:
        out_path = Path(tmpd) / "replay.json"
        proc = subprocess.run(
            [sys.executable, str(EVAL_TOOL), "--out", str(out_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.returncode == 0
        assert out_path.read_text(encoding="utf-8") == committed

    parsed = json.loads(committed)
    assert parsed["schema_version"] == 2
    assert len(parsed["runs_loaded"]) == 8
    assert parsed["routing_evaluation"]["direct_vs_escalation_equivalence"]["all_tasks_equal"]
    assert (
        parsed["routing_evaluation"]["hindsight_ceilings"]["all_8_union"]["eval_296_solved"] == 234
    )
    assert parsed["calibrated_closed_loop_v41_reference"]["source_file"] == (
        "calibrated_closed_loop_v41_results.json"
    )
    assert parsed["group_split_conformal"]["by_result_type_and_memory"][
        "insufficient_support_groups"
    ]


def test_audit_literal_extraction_methods_edge_cases() -> None:
    tasks = [
        {"id": "t_types", "prompt": "Take i32 x and f32 y in a 64-bit mask."},
        {"id": "t_quoted", "prompt": "Check byte in '0'..'9' and clamp to 127."},
        {"id": "t_neg_rep", "prompt": "Add -5, -5, and 17 to 4x4 buffer."},
    ]
    outcomes = {
        "v81_4b_exp_b": {"t_types": 1, "t_quoted": 0, "t_neg_rep": 1},
        "v90_4b_v5_pilot_sft": {"t_types": 0, "t_quoted": 1, "t_neg_rep": 1},
    }
    audit = audit_literal_extraction_methods(tasks, outcomes, threshold=2)
    assert audit["total"] == 3
    assert "t_types" in audit["changed_task_ids"]
    assert "t_quoted" in audit["changed_task_ids"]
    by_id = {row["task_id"]: row for row in audit["changed_examples"]}
    assert by_id["t_types"]["semantic_literal_count"] == 0
    assert by_id["t_quoted"]["extracted_i32_lits"] == [127]
