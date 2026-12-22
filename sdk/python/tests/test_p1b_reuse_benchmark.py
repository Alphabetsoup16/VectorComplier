"""CPU & live-Wasmtime tests for Issue #23 P1b multi-workflow reuse-over-time benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from vectorcompiler.client import ManifoldClient
from vectorcompiler.reuse_benchmark import (
    GUARD_PREFIX_HEX,
    GUARD_SUFFIX_HEX,
    build_telemetry_pipeline_plan,
    eval_telemetry_pipeline_oracle,
    exec_telemetry_pipeline_wasmtime,
    synth_telemetry_node_ir,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EVAL_TOOL = REPO_ROOT / "mlx" / "tools" / "eval_p1b_reuse_benchmark.py"
COMMITTED_JSON = REPO_ROOT / "benchmarks" / "results" / "p1b_reuse_over_time_benchmark.json"


def _strip_wall_timings(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_wall_timings(v) for k, v in obj.items() if not k.startswith("measured_")}
    if isinstance(obj, list):
        return [_strip_wall_timings(x) for x in obj]
    return obj


def test_telemetry_pipeline_live_wasmtime_preserves_guard_bytes() -> None:
    plan = build_telemetry_pipeline_plan(clamp_max=50, weight=3, bias=2)
    node_irs = {n.node_id: synth_telemetry_node_ir(n) for n in plan.nodes}
    vals = [-10, 15, 100, 50, 0]
    thr = 20
    with ManifoldClient() as mc:
        got_score, got_hex = exec_telemetry_pipeline_wasmtime(
            mc, plan, node_irs, {"values": vals, "threshold": thr}
        )
    exp_score, exp_hex = eval_telemetry_pipeline_oracle(
        vals, clamp_max=50, threshold=thr, weight=3, bias=2
    )
    assert got_score == exp_score
    assert got_hex == exp_hex
    assert got_hex.startswith(GUARD_PREFIX_HEX)
    assert got_hex.endswith(GUARD_SUFFIX_HEX)


def test_p1b_benchmark_deterministic_counts_and_safety() -> None:
    assert COMMITTED_JSON.exists()
    committed = json.loads(COMMITTED_JSON.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmpd:
        out_path = Path(tmpd) / "p1b.json"
        subprocess.run([sys.executable, str(EVAL_TOOL), "--out", str(out_path)], check=True)
        rerun = json.loads(out_path.read_text(encoding="utf-8"))

    assert _strip_wall_timings(rerun) == _strip_wall_timings(committed)

    st = committed["strategies"]
    for name, rep in st.items():
        assert rep["total_requests"] == 240
        assert rep["wrong_reuse_count"] == 0, f"{name} had wrong reuse!"

    assert (
        st["incremental_edits"]["avoided_synth_nodes"] > st["reusable_plans"]["avoided_synth_nodes"]
    )
    assert st["incremental_edits"]["total_synth_nodes"] < st["clean_rebuild"]["total_synth_nodes"]
    assert st["incremental_edits"]["evictions"] < st["reusable_plans"]["evictions"]
    assert st["incremental_edits"]["stale_evidence_rejections"] > 0
    assert st["incremental_edits"]["cross_tenant_rejections"] > 0
    assert st["incremental_edits"]["break_even_request"] == 1
    assert (
        st["helper_reuse"]["avoided_synth_nodes"] > st["incremental_edits"]["avoided_synth_nodes"]
    )
    assert committed["static_dflash_motifs_status"]["status"] == "stopped_for_speed"


def test_p13_real_cost_economics_cold_warm_invalidation_isolation() -> None:
    from vectorcompiler.reuse_benchmark import run_real_cost_economics_benchmark

    rep = run_real_cost_economics_benchmark(
        project_count=4, requests_per_project=6, alternate_order=True
    )
    clean = rep["modes"]["clean_cold"]
    inc = rep["modes"]["incremental_cold_then_warm"]
    assert clean["wrong_reuse_count"] == 0
    assert inc["wrong_reuse_count"] == 0
    assert inc["total_model_calls"] < clean["total_model_calls"]
    assert inc["warm_repeat_model_calls"] < clean["warm_repeat_model_calls"]
    assert inc["cold_first_request_model_calls"] == clean["cold_first_request_model_calls"]
    assert inc["context_switches"] > 0
    assert inc["measured_peak_memory_bytes"] > 0
