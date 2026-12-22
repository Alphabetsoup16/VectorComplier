"""CPU tests for Issue #23 P2 frozen group splits and evidence-backed decision gate."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from vectorcompiler.p2_decision_gate import build_frozen_group_splits

REPO_ROOT = Path(__file__).resolve().parents[3]
EVAL_TOOL = REPO_ROOT / "mlx" / "tools" / "eval_p2_decision_gate.py"
COMMITTED_JSON = REPO_ROOT / "benchmarks" / "results" / "p2_decision_gate_report.json"
ALGO_SUITE = REPO_ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"
RW_SUITE = REPO_ROOT / "benchmarks" / "real_world_bench_v2" / "suite.json"


def test_frozen_group_splits_have_zero_overlap() -> None:
    splits = build_frozen_group_splits(
        algo_suite_path=ALGO_SUITE,
        rw_suite_path=RW_SUITE if RW_SUITE.exists() else None,
    )
    assert splits["disjointness_verified"] is True
    for axis in splits["development"]:
        s_dev = set(splits["development"][axis])
        s_val = set(splits["research_validation"][axis])
        s_seal = set(splits["sealed_confirmation"][axis])
        assert not (s_dev & s_val), f"dev/val overlap on {axis}"
        assert not (s_dev & s_seal), f"dev/seal overlap on {axis}"
        assert not (s_val & s_seal), f"val/seal overlap on {axis}"


def test_p2_decision_gate_cli_determinism_and_verdicts() -> None:
    assert COMMITTED_JSON.exists()
    committed = COMMITTED_JSON.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmpd:
        out_path = Path(tmpd) / "p2.json"
        subprocess.run([sys.executable, str(EVAL_TOOL), "--out", str(out_path)], check=True)
        assert out_path.read_text(encoding="utf-8") == committed

    parsed = json.loads(committed)
    valid_statuses = {"demonstrated", "inconclusive", "stopped"}
    phases = parsed["phase_statuses"]
    for name, info in phases.items():
        assert info["status"] in valid_statuses, f"bad status for {name}: {info}"
        assert info["reason"]
    assert phases["P0b_search_order_and_loop_diag"]["status"] == "stopped"
    assert phases["P0c_direct_routing_and_literal_audit"]["status"] == "stopped"
    assert phases["P1a_intermediate_trace_and_local_repair"]["status"] == "demonstrated"
    assert phases["P1a_frozen_4b_v92_algobench160"]["status"] == "stopped"
    assert phases["P1a_frozen_4b_v92_intermediate_trace_repair"]["status"] == "inconclusive"
    assert phases["P1b_reuse_over_time"]["status"] == "demonstrated"
    assert phases["P1b_static_dflash_motifs"]["status"] == "stopped"
    assert phases["P1_capped_4b_v92_real_trace_repair_dev12"]["status"] == "stopped"
    assert phases["P11_capped_4b_v92_stage_conditioned_2fam"]["status"] == "stopped"
    assert phases["P2_v94_two_seed_and_14b_promotion"]["status"] == "demonstrated"
    assert phases["P2_confirmation_v2_one_shot"]["status"] == "stopped"
    assert parsed["training_justified_now"] is False


def test_p2_decision_gate_independent_criterion_flips() -> None:
    from vectorcompiler.p2_decision_gate import (
        build_reserved_confirmation_manifest,
        compute_training_gate,
        evaluate_p2_decision_gate,
        evaluate_paired_arm_gate,
    )

    # 1. Missing input -> inconclusive.
    g_miss = evaluate_paired_arm_gate(
        arm_solved=10,
        control_solved=5,
        total=10,
        only_arm=5,
        only_control=0,
        arm_wrong_accepts=0,
        control_wrong_accepts=0,
        missing_inputs=("p1a_4b_v92_algobench160_repair_results.json",),
    )
    assert g_miss["verdict"] == "inconclusive"

    # 2. Zero usable traces -> inconclusive (even with positive score!).
    g_tr0 = evaluate_paired_arm_gate(
        arm_solved=10,
        control_solved=7,
        total=10,
        only_arm=3,
        only_control=0,
        arm_wrong_accepts=0,
        control_wrong_accepts=0,
        usable_traces=0,
        require_usable_traces=True,
    )
    assert g_tr0["verdict"] == "inconclusive"

    # 3. Net paired gain +1 vs +2 flips verdict independently!
    g_1 = evaluate_paired_arm_gate(
        arm_solved=108,
        control_solved=107,
        total=160,
        only_arm=1,
        only_control=0,
        arm_wrong_accepts=3,
        control_wrong_accepts=3,
    )
    g_2 = evaluate_paired_arm_gate(
        arm_solved=109,
        control_solved=107,
        total=160,
        only_arm=2,
        only_control=0,
        arm_wrong_accepts=3,
        control_wrong_accepts=3,
    )
    assert g_1["verdict"] == "stopped" and g_2["verdict"] == "demonstrated"

    # 4. Wrong-accept increase flips verdict to stopped.
    g_wa = evaluate_paired_arm_gate(
        arm_solved=110,
        control_solved=107,
        total=160,
        only_arm=3,
        only_control=0,
        arm_wrong_accepts=4,
        control_wrong_accepts=3,
    )
    assert g_wa["verdict"] == "stopped"

    # 5. Wrong reuse > 0 flips verdict to stopped.
    g_wr = evaluate_paired_arm_gate(
        arm_solved=110,
        control_solved=107,
        total=160,
        only_arm=3,
        only_control=0,
        arm_wrong_accepts=3,
        control_wrong_accepts=3,
        wrong_reuse_count=1,
    )
    assert g_wr["verdict"] == "stopped"

    # 6. Empty results dir produces inconclusive statuses instead of crashing or hard-coding.
    with tempfile.TemporaryDirectory() as tmpd:
        rep_empty = evaluate_p2_decision_gate(
            results_dir=Path(tmpd),
            algo_suite_path=ALGO_SUITE,
        )
        assert (
            rep_empty["phase_statuses"]["P1a_frozen_4b_v92_algobench160"]["status"]
            == "inconclusive"
        )
        assert rep_empty["phase_statuses"]["P1b_reuse_over_time"]["status"] == "inconclusive"

    # 7. Training gate flips to True ONLY when ALL 5 pre-scaling criteria hold.
    all_ok = {
        "residual_gap_verified": True,
        "aggregate_leakage_audit_passed": True,
        "matched_4b_controls_passed": True,
        "independent_seeds_count": 2,
        "untouched_confirmation_reserved": True,
    }
    assert compute_training_gate(**all_ok)[0] is True
    for key in list(all_ok):
        flipped = dict(all_ok)
        flipped[key] = 1 if key == "independent_seeds_count" else False
        assert compute_training_gate(**flipped)[0] is False, f"{key} failed to gate training!"

    # 8. Reserved confirmation_v2 manifest exists and matches generator deterministically.
    conf_path = REPO_ROOT / "benchmarks" / "research_v1" / "confirmation_v2_manifest.json"
    assert conf_path.exists()
    on_disk = json.loads(conf_path.read_text(encoding="utf-8"))
    gen = build_reserved_confirmation_manifest()
    assert on_disk == gen
    algo_ids = {str(t["id"]) for t in json.loads(ALGO_SUITE.read_text(encoding="utf-8"))["tasks"]}
    conf_ids = {tid for g in gen["groups"] for tid in g["reserved_task_ids"]}
    assert not (conf_ids & algo_ids)
