"""CPU tests for the structural and trace repair diagnostics."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = REPO_ROOT / "sdk" / "python"
MLX_ROOT = REPO_ROOT / "mlx"
TOOLS_ROOT = MLX_ROOT / "tools"
for _p in (SDK_ROOT, MLX_ROOT, TOOLS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_phase2d_structure_roles_cloud import (  # noqa: E402
    DEPLOYABLE_ARMS,
    LEGACY_ORACLE_ARM_ALIAS,
    ORACLE_ARM,
    REFERENCE_PREFIX_ARM,
    audit_matrix_vocab_coverage,
    build_arm_specs,
    classify_eval_failure,
)


def _find_manifold_bin() -> Path | None:
    env_bin = os.environ.get("MANIFOLD_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    cand = REPO_ROOT / "target" / "release" / "manifold"
    return cand if cand.is_file() else None


def test_eval_phase2d_self_test_and_oracle_prefixes() -> None:
    proc = subprocess.run(
        [sys.executable, str(MLX_ROOT / "eval_phase2d_structure_roles_cloud.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "self-test PASSED" in proc.stdout

    by_arm = build_arm_specs()
    assert REFERENCE_PREFIX_ARM == "reference_prefix_predicted_body"
    assert LEGACY_ORACLE_ARM_ALIAS == "oracle_structure_predicted_body"
    assert ORACLE_ARM == REFERENCE_PREFIX_ARM
    assert ORACLE_ARM not in DEPLOYABLE_ARMS
    assert all(not t["diagnostic_only"] for arm in DEPLOYABLE_ARMS for t in by_arm[arm])
    assert all(t["diagnostic_only"] for t in by_arm[ORACLE_ARM])
    assert all(t["hint_source"] == "prompt_only" for t in by_arm["baseline"])
    assert all(t["hint_source"] == "fixture_metadata_contract" for t in by_arm["roles_only"])
    assert all(t["hint_source"] == "fixture_metadata_loop_kind" for t in by_arm["structure_only"])
    assert all(
        t["hint_source"] == "fixture_metadata_contract_and_loop_kind" for t in by_arm["both"]
    )
    assert all(
        t["legacy_arm_alias"] == LEGACY_ORACLE_ARM_ALIAS
        and t["hint_source"] == "reference_ir_prefix_forced_decode"
        for t in by_arm[ORACLE_ARM]
    )
    cov = audit_matrix_vocab_coverage()
    assert len(cov) == 8
    assert all("stop_reason" in row and "max_local_index" in row for row in cov)
    assert (
        classify_eval_failure(
            {"ok": True}, {"all_passed": False, "trapped": True, "trap_reason": "fuel"}
        )
        == "trap_fuel"
    )

    # When manifold binary is present, verify every oracle skeleton prefix is accepted by mask-server.
    manifold_bin = _find_manifold_bin()
    if manifold_bin is not None:
        mproc = subprocess.Popen(
            [str(manifold_bin), "mask-server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            assert mproc.stdin is not None and mproc.stdout is not None
            for task in by_arm[ORACLE_ARM]:
                req = {
                    "mode": "typed_wasm",
                    "param_types": task["param_types"],
                    "result_type": task["result_type"],
                    "num_locals": len(task["locals"]),
                    "locals": task["locals"],
                    "allow_memory": task["has_memory"],
                    "max_body_tokens": 128,
                    "max_control_depth": 6,
                    "imports": [],
                    "helpers": [],
                    "prefix_names": task["oracle_prefix_names"],
                    "decode": False,
                }
                mproc.stdin.write(json.dumps(req) + "\n")
                mproc.stdin.flush()
                resp = json.loads(mproc.stdout.readline())
                assert resp.get("ok"), f"Invalid oracle prefix for {task['task_id']}: {resp}"
        finally:
            if mproc.stdin:
                mproc.stdin.close()
            mproc.wait(timeout=3)


def test_p1a_frozen_cloud_self_test() -> None:
    proc_p1a = subprocess.run(
        [sys.executable, str(MLX_ROOT / "eval_p1a_frozen_cloud.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_p1a.returncode == 0, f"stderr={proc_p1a.stderr}\nstdout={proc_p1a.stdout}"
    assert "self-test PASSED" in proc_p1a.stdout
