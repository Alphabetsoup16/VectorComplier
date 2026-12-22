"""CPU & live-Wasmtime tests for Issue #23 P0.3 composition substitution diagnostics."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from vectorcompiler.composition_diag import (
    build_private_capture_inventory,
    run_p03_composition_diagnostic,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EVAL_TOOL = REPO_ROOT / "mlx" / "tools" / "eval_p03_composition_diag.py"
COMMITTED_JSON = REPO_ROOT / "benchmarks" / "results" / "p03_composition_substitution_cpu.json"


def test_p03_substitution_matrix_and_cli_determinism() -> None:
    assert COMMITTED_JSON.exists()
    committed = COMMITTED_JSON.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmpd:
        out_path = Path(tmpd) / "p03.json"
        subprocess.run([sys.executable, str(EVAL_TOOL), "--out", str(out_path)], check=True)
        assert out_path.read_text(encoding="utf-8") == committed

    parsed = json.loads(committed)
    tasks = {t["task_id"]: t for t in parsed["substitution_matrix"]["tasks"]}
    assert tasks["above_mean_count_i32"]["diagnosis"] == "both_predicted_stages_fail_independently"
    assert (
        tasks["above_mean_count_i32"]["cells"]["trusted_helper__trusted_caller"][
            "helper_execution_status"
        ]
        == "executed_all_cases"
    )
    assert tasks["weighted_clamp_pair_i32"]["diagnosis"] == "binding_or_wiring_failure"
    dead = tasks["discarded_helper_return_control"]
    assert (
        dead["cells"]["trusted_helper__predicted_caller"]["helper_execution_status"]
        == "executed_all_cases"
    )
    assert dead["cells"]["trusted_helper__predicted_caller"]["executed_but_irrelevant"] is True
    assert dead["cells"]["trusted_helper__predicted_caller"]["discarded_return_detected"] is True

    loops = parsed["loop_structure_diagnostic"]["arms"]
    assert loops["full_reference_masked_runtime"]["passed_all"] is True
    assert loops["reference_control_predicted_expr_holes"]["passed_all"] is False
    assert loops["trusted_exprs_predicted_control_flow"]["passed_all"] is False

    inv = build_private_capture_inventory(REPO_ROOT / "benchmarks" / "results")
    assert inv["private_captures_uploaded"] is False
    assert all(a["raw_candidate_ir_public"] is False for a in inv["artifacts"])
    assert (
        run_p03_composition_diagnostic(REPO_ROOT / "benchmarks" / "results")["diagnostic_only"]
        is True
    )
