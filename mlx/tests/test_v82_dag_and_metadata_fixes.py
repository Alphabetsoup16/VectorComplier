"""Unit tests for v8.2 DAG, CompositionalBench, and SFT trainer metadata fixes."""

from __future__ import annotations

import sys
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[2]
for _p in (WORKTREE / "mlx", WORKTREE / "sdk" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dag_stage_planner import describe_compositional_task  # noqa: E402
from vectorcompiler.dag_outliner import (  # noqa: E402
    _classify_dag_error,
    build_dag_outline_prompt,
    parse_stage_specs_json,
)


def test_build_dag_outline_prompt_unit_cases_toggle_and_parse() -> None:
    p_default = build_dag_outline_prompt(
        "Compute f(n)",
        "nested_loop_2stage",
        param_types=["i32"],
        result_type="i32",
        has_memory=False,
    )
    assert "no unit_cases" in p_default

    p_units = build_dag_outline_prompt(
        "Compute f(n)",
        "nested_loop_2stage",
        param_types=["i32"],
        result_type="i32",
        has_memory=False,
        allow_unit_cases=True,
    )
    assert "no unit_cases" not in p_units
    assert '"unit_cases":[{"args":[...],"expect":...}]' in p_units

    sample_json = (
        '{"stages":['
        '{"name":"step","prompt":"Return a + 1","params":["i32"],"locals":[],"result":"i32",'
        '"has_memory":false,"depends_on":[],"unit_cases":[{"args":[2],"expect":3},{"args":[5],"expect":6}]},'
        '{"name":"root","prompt":"Call helper 0 (via call_local_0) on a","params":["i32"],'
        '"locals":[],"result":"i32","has_memory":false,"depends_on":["step"]}'
        "]}"
    )
    specs = parse_stage_specs_json(
        sample_json, fallback_param_types=["i32"], fallback_result_type="i32"
    )
    assert specs is not None and len(specs) == 2
    assert len(specs[0].unit_cases) == 2
    assert specs[0].unit_cases[0] == {
        "args": [{"type": "i32", "value": 2}],
        "expect": {"type": "i32", "value": 3},
    }


def test_classify_dag_error_subcategories() -> None:
    assert (
        _classify_dag_error("root stage s omitted required call_local") == "root_missing_call_local"
    )
    assert _classify_dag_error("stage synthesis returned no candidates for h") == "no_candidates"
    assert _classify_dag_error("wasm trap: out of bounds memory access") == "trap_oob"
    assert _classify_dag_error("all fuel consumed during execution") == "trap_fuel"
    assert (
        _classify_dag_error("planned multi-function module failed validation") == "validation_err"
    )
    assert _classify_dag_error("case 0 expected 7 got 3") == "e2e_mismatch"
    assert _classify_dag_error("something weird") == "other"


def test_describe_compositional_task_uses_call_local_indices() -> None:
    task_one = {
        "param_types": ["i32", "i32"],
        "result_type": "i32",
        "helpers": [
            {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "i32_mul"},
                    {"op": "return"},
                ],
            }
        ],
        "public_cases": [{"args": [2, 3], "expect": 7}],
    }
    p1, s1 = describe_compositional_task(task_one)
    assert "(via call_local_0)" in p1
    assert "(via call_local)" not in p1
    assert s1 is not None and len(s1) == 2

    task_two = dict(task_one)
    task_two["helpers"] = [task_one["helpers"][0], task_one["helpers"][0]]
    p2, s2 = describe_compositional_task(task_two)
    assert "helper 0 (via call_local_0)" in p2
    assert "helper 1 (via call_local_1)" in p2
    assert s2 is not None and len(s2) == 3


def test_sft_and_dag_eval_cli_and_metadata_fields() -> None:
    sft_src = (WORKTREE / "mlx" / "train_v40_sft_cloud.py").read_text(encoding="utf-8")
    assert '"train_file": (str(train_path) if args.epochs > 0 else None)' in sft_src
    assert '"val_file": str(val_path)' in sft_src
    assert '"eval_batch_size": int(args.eval_batch_size)' in sft_src
    assert '"length_bucket_window": int(args.length_bucket_window)' in sft_src

    dag_src = (WORKTREE / "mlx" / "train_and_eval_dag_outliner_v41.py").read_text(encoding="utf-8")
    assert '"--comp-prompt-mode"' in dag_src
    assert '"--allow-planner-unit-cases"' in dag_src
    assert '"--max-stage-beam"' in dag_src
    assert '":".join(r_parts[:2])[:64]' in dag_src
    assert '"compositional_bench_v1_pbe": res_comp_pbe' in dag_src
    assert '"compositional_bench_v1_nl": res_comp_nl' in dag_src
