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
    assert phases["P1b_reuse_over_time"]["status"] == "demonstrated"
    assert phases["P1b_static_dflash_motifs"]["status"] == "stopped"
    assert parsed["training_justified_now"] is False
