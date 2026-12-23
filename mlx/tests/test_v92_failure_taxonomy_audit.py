"""Tests for `mlx/tools/audit_v92_failure_modes.py` (offline + privacy + determinism)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "sdk" / "python", REPO_ROOT / "mlx", REPO_ROOT / "mlx" / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_v92_failure_modes import build_failure_taxonomy_audit  # noqa: E402

COMMITTED = REPO_ROOT / "benchmarks" / "results" / "v92_failure_taxonomy_audit.json"


def test_committed_v92_failure_taxonomy_audit_invariants() -> None:
    assert COMMITTED.is_file()
    raw = COMMITTED.read_text(encoding="utf-8")
    assert ("vectorcompiler" + "-v13") not in raw
    assert ("vectorcompiler" + "-data-v13") not in raw

    data = json.loads(raw)
    assert data["schema_version"] == 1
    assert data["algobench_v1_4b_v92_bo8"]["total_tasks"] == 160
    assert data["algobench_v1_4b_v92_bo8"]["residual_failures"] == 49
    assert data["compositional_dag_diagnostic"]["total"] == 20
    assert data["compositional_dag_diagnostic"]["passed"] == 10
    assert data["compositional_dag_diagnostic"]["failed"] == 10
    assert data["real_world_bench_v2_diagnostic"]["total"] == 40
    assert data["real_world_bench_v2_diagnostic"]["solved_union"] == 11
    assert data["real_world_bench_v2_diagnostic"]["missed_union"] == 29
    if data["live_oracle_verified"]:
        assert data["algobench_v1_4b_v92_bo8"]["v5_oracle_decode_ok"] == 49
        assert data["compositional_dag_diagnostic"]["v5_oracle_decode_ok"] == 20
        assert data["real_world_bench_v2_diagnostic"]["v5_oracle_decode_ok"] == 40
        assert data["real_world_bench_v2_diagnostic"]["v5_wasmtime_ok"] == 40


def test_failure_taxonomy_audit_offline_determinism() -> None:
    kwargs = {
        "algo_suite_path": REPO_ROOT / "benchmarks" / "algo_bench_v1" / "suite.json",
        "rw_suite_path": REPO_ROOT / "benchmarks" / "real_world_bench_v2" / "suite.json",
        "p1a_results_path": REPO_ROOT
        / "benchmarks"
        / "results"
        / "p1a_4b_v92_algobench160_repair_results.json",
        "v92_4b_path": REPO_ROOT / "benchmarks" / "results" / "v92_4b_v5_sft_results.json",
        "v92_14b_path": REPO_ROOT / "benchmarks" / "results" / "v92_14b_v5_sft_results.json",
        "manifold_bin": None,
        "train_jsonl": None,
    }
    r1 = build_failure_taxonomy_audit(**kwargs)
    r2 = build_failure_taxonomy_audit(**kwargs)
    assert r1 == r2
    assert r1["algobench_v1_4b_v92_bo8"]["clusters_by_family"]["compositional_dag"][
        "p2_splits"
    ] == {"development": 10}
    assert r1["algobench_v1_4b_v92_bo8"]["clusters_by_family"]["multi_loop_long"]["p2_splits"] == {
        "sealed_confirmation": 16
    }
