"""CPU & live-Wasmtime tests for Issue #23 P0a/P0b evidence integrity and search order."""

from __future__ import annotations

from typing import Any

import numpy as np
from vectorcompiler.client import ManifoldClient
from vectorcompiler.dag_outliner import (
    COMBINATION_ORDERS,
    DAG_EVIDENCE_SCHEMA_VERSION,
    CompositionalDagExecutor,
    LearnedWavefrontOutliner,
    StageSpec,
    _iter_stage_combinations,
)
from vectorcompiler.helper_library import inspect_helper_execution


def _always_decompose_outliner(d_model: int = 8) -> LearnedWavefrontOutliner:
    x = np.full((8, 2 * d_model), 1.0, dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return LearnedWavefrontOutliner.fit(
        x,
        np.ones(8, dtype=np.float32),
        np.full(8, 1, dtype=np.int64),
        np.full(8, 2.0, dtype=np.float32),
        d_model=d_model,
        hidden_dim=16,
        steps=80,
        lr=0.08,
        seed=17,
    )


def _helper_mul(factor: int, *, name: str = "h0") -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": name,
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": int(factor)},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
        },
    }


def _root_call_add(helper_idx: int = 0, *, add_k: int = 1, name: str = "root") -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": name,
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "call_local", "index": int(helper_idx)},
                {"op": "i32_const", "value": int(add_k)},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }


def test_p0a_inspect_helper_execution_six_edge_cases_live_wasmtime() -> None:
    h0 = {
        "sig": {"params": ["i32"], "results": ["i32"]},
        "locals": [],
        "body": [
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 2},
            {"op": "i32_mul"},
            {"op": "return"},
        ],
    }
    h1 = {
        "sig": {"params": ["i32"], "results": ["i32"]},
        "locals": [],
        "body": [
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 3},
            {"op": "i32_mul"},
            {"op": "return"},
        ],
    }

    with ManifoldClient() as mc:
        # 1. Dead call: statically present, dynamically never executed.
        dead_mod = {
            "program_ir_version": 2,
            "export_name": "run",
            "helpers": [h0],
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "i32_const", "value": 0},
                    {
                        "op": "if_else",
                        "then_body": [
                            {"op": "local_get", "index": 0},
                            {"op": "call_local", "index": 0},
                            {"op": "drop"},
                        ],
                        "else_body": [],
                    },
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 5},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
            },
        }
        dead_info = inspect_helper_execution(
            mc, dead_mod, [[[4], 9]], helper_func_index=0, check_output_sensitivity=True
        )
        assert dead_info["static_target_present"] is True
        assert dead_info["execution_status"] == "not_executed"
        assert dead_info["cases_executed"] == 0
        assert dead_info["output_sensitivity"] == "not_executed"

        # 2. Wrong helper: root calls call_local(1), never call_local(0).
        wrong_mod = {
            "program_ir_version": 2,
            "export_name": "run",
            "helpers": [h0, h1],
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "call_local", "index": 1},
                    {"op": "return"},
                ],
            },
        }
        info_h0 = inspect_helper_execution(mc, wrong_mod, [[[5], 15]], helper_func_index=0)
        info_h1 = inspect_helper_execution(mc, wrong_mod, [[[5], 15]], helper_func_index=1)
        assert info_h0["static_target_present"] is False
        assert info_h0["execution_status"] == "not_executed"
        assert info_h1["static_target_present"] is True
        assert info_h1["execution_status"] == "executed_all_cases"

        # 3. Legal conditional skip: executed on x=5, skipped on x=0.
        cond_mod = {
            "program_ir_version": 2,
            "export_name": "run",
            "helpers": [h0],
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_gt_s"},
                    {
                        "op": "if_else",
                        "result": "i32",
                        "then_body": [
                            {"op": "local_get", "index": 0},
                            {"op": "call_local", "index": 0},
                        ],
                        "else_body": [{"op": "i32_const", "value": 0}],
                    },
                    {"op": "return"},
                ],
            },
        }
        cond_info = inspect_helper_execution(mc, cond_mod, [[[0], 0], [[5], 10]])
        assert cond_info["static_target_present"] is True
        assert cond_info["execution_status"] == "executed_some_cases"
        assert cond_info["cases_tested"] == 2
        assert cond_info["cases_executed"] == 1
        assert cond_info["case_executed"] == [False, True]

        # 4. Import-only module (no local helpers) -> inapplicable.
        imp_only_mod = {
            "program_ir_version": 2,
            "export_name": "run",
            "imports": [
                {
                    "module": "std.math",
                    "name": "isqrt",
                    "sig": {"params": ["i32"], "results": ["i32"]},
                }
            ],
            "helpers": [],
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "call_import", "index": 0},
                    {"op": "return"},
                ],
            },
        }
        imp_info = inspect_helper_execution(mc, imp_only_mod, [[[9], 3]])
        assert imp_info["execution_status"] == "inapplicable"
        assert imp_info["output_sensitivity"] == "inapplicable"
        assert imp_info["import_count"] == 1
        assert imp_info["wasm_func_index"] is None

        # 5. Pre-existing trap -> unknown (never mislabeled as executed!).
        trap_mod = {
            "program_ir_version": 2,
            "export_name": "run",
            "helpers": [h0],
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_div_s"},
                    {"op": "return"},
                ],
            },
        }
        trap_info = inspect_helper_execution(mc, trap_mod, [[[4], 8]])
        assert trap_info["orig_all_passed"] is False
        assert trap_info["preexisting_trap"] is True
        assert trap_info["execution_status"] == "unknown"

        # 6. Live call whose result is discarded vs contributing.
        discard_mod = {
            "program_ir_version": 2,
            "export_name": "run",
            "helpers": [h0],
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "call_local", "index": 0},
                    {"op": "drop"},
                    {"op": "i32_const", "value": 7},
                    {"op": "return"},
                ],
            },
        }
        contrib_mod = {
            "program_ir_version": 2,
            "export_name": "run",
            "helpers": [h0],
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "call_local", "index": 0},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
            },
        }
        disc_info = inspect_helper_execution(
            mc, discard_mod, [[[4], 7]], check_output_sensitivity=True
        )
        cont_info = inspect_helper_execution(
            mc, contrib_mod, [[[4], 9]], check_output_sensitivity=True
        )
        assert disc_info["execution_status"] == "executed_all_cases"
        assert disc_info["output_sensitivity"] == "discarded_or_insensitive"
        assert "not_general_necessity" in str(disc_info["sensitivity_note"])
        assert cont_info["execution_status"] == "executed_all_cases"
        assert cont_info["output_sensitivity"] == "output_sensitive"
        assert "not_general_necessity" in str(cont_info["sensitivity_note"])

        # 7. Combined imports + helpers: wasm_func_index includes import offset.
        combo_mod = {
            "program_ir_version": 2,
            "export_name": "run",
            "imports": [
                {
                    "module": "std.math",
                    "name": "isqrt",
                    "sig": {"params": ["i32"], "results": ["i32"]},
                }
            ],
            "helpers": [h0],
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "call_import", "index": 0},
                    {"op": "call_local", "index": 0},
                    {"op": "return"},
                ],
            },
        }
        combo_info = inspect_helper_execution(
            mc, combo_mod, [[[16], 8]], helper_func_index=0, check_output_sensitivity=True
        )
        assert combo_info["import_count"] == 1
        assert combo_info["wasm_func_index"] == 1
        assert combo_info["execution_status"] == "executed_all_cases"
        assert combo_info["output_sensitivity"] == "output_sensitive"

        # 8. Unavailable cases -> unknown (never verified).
        no_case_info = inspect_helper_execution(mc, contrib_mod, [])
        assert no_case_info["execution_status"] == "unknown"
        assert no_case_info["output_sensitivity"] == "not_tested"


def test_p0a_dag_executor_evidence_labels_and_mixed_failures() -> None:
    model = _always_decompose_outliner()
    specs = [
        StageSpec(name="h0", prompt="double x", params=("i32",), result="i32"),
        StageSpec(
            name="root",
            prompt="call h0 then add 1",
            params=("i32",),
            result="i32",
            depends_on=("h0",),
        ),
    ]
    e2e = [
        {"args": [{"type": "i32", "value": 4}], "expect": {"type": "i32", "value": 9}},
        {"args": [{"type": "i32", "value": 7}], "expect": {"type": "i32", "value": 15}},
    ]
    h_good = _helper_mul(2)
    h_fuel = {
        "program_ir_version": 2,
        "export_name": "h0",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "loop", "body": [{"op": "br", "depth": 0}]},
                {"op": "i32_const", "value": 0},
                {"op": "return"},
            ],
        },
    }
    h_wrong = _helper_mul(3)
    r_no_call = {
        "program_ir_version": 2,
        "export_name": "root",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }
    r_good = _root_call_add(0, add_k=1)

    with ManifoldClient() as mc:
        exe = CompositionalDagExecutor(model, mc, threshold=0.5)

        # require_helper_call=False must NOT report helper_calls_verified=True!
        res_opt = exe.execute(
            "x*2+1",
            np.full((3, 8), 1.0, dtype=np.float32),
            param_types=("i32",),
            stage_synth_fn=lambda _s, _h: None,
            stage_candidates_fn=lambda sp, _h: [h_good] if sp.name == "h0" else [r_no_call],
            flat_synth_fn=lambda: None,
            e2e_typed_cases=e2e,
            stage_specs_override=specs,
            require_behavioral_verify=True,
            require_helper_call=False,
        )
        assert res_opt.ok and res_opt.used_decomposition
        assert res_opt.evidence_schema_version == DAG_EVIDENCE_SCHEMA_VERSION
        assert res_opt.helper_call_requirement == "optional"
        assert res_opt.static_target_present is False
        assert res_opt.helper_calls_verified is False
        assert res_opt.helper_execution_status == "unknown"
        assert res_opt.behavior_checked is True
        assert res_opt.hidden_outcome == "unknown"

        # Default verify_helper_execution_runtime=False keeps helper_execution_status="unknown".
        res_default = exe.execute(
            "x*2+1",
            np.full((3, 8), 1.0, dtype=np.float32),
            param_types=("i32",),
            stage_synth_fn=lambda _s, _h: None,
            stage_candidates_fn=lambda sp, _h: [h_good] if sp.name == "h0" else [r_good],
            flat_synth_fn=lambda: None,
            e2e_typed_cases=e2e,
            stage_specs_override=specs,
            require_behavioral_verify=True,
            require_helper_call=True,
        )
        assert res_default.ok and res_default.helper_call_requirement == "required"
        assert res_default.static_target_present is True
        assert res_default.helper_execution_status == "unknown"
        assert res_default.helper_calls_verified is True

        # Opt-in runtime verification proves dynamic execution + output sensitivity.
        res_rt = exe.execute(
            "x*2+1",
            np.full((3, 8), 1.0, dtype=np.float32),
            param_types=("i32",),
            stage_synth_fn=lambda _s, _h: None,
            stage_candidates_fn=lambda sp, _h: [h_good] if sp.name == "h0" else [r_good],
            flat_synth_fn=lambda: None,
            e2e_typed_cases=e2e,
            stage_specs_override=specs,
            require_behavioral_verify=True,
            require_helper_call=True,
            verify_helper_execution_runtime=True,
            check_helper_output_sensitivity=True,
        )
        assert res_rt.ok and res_rt.helper_execution_status == "executed_all_cases"
        assert res_rt.helper_execution_details[0]["output_sensitivity"] == "output_sensitive"
        assert res_rt.helper_calls_verified is True

        # Mixed failures survive aggregation without overwriting one another!
        res_mixed = exe.execute(
            "x*2+1",
            np.full((3, 8), 1.0, dtype=np.float32),
            param_types=("i32",),
            stage_synth_fn=lambda _s, _h: None,
            stage_candidates_fn=lambda sp, _h: [h_fuel, h_wrong] if sp.name == "h0" else [r_good],
            flat_synth_fn=lambda: None,
            e2e_typed_cases=e2e,
            stage_specs_override=specs,
            require_behavioral_verify=True,
            require_helper_call=True,
        )
        assert res_mixed.fallback_to_flat is True
        assert len(res_mixed.attempt_records) == 2
        assert res_mixed.attempt_failure_counts == {"e2e_mismatch": 1, "trap_fuel": 1}
        assert res_mixed.attempt_records[0]["stage_ranks"] == [0, 0]
        assert res_mixed.attempt_records[1]["stage_ranks"] == [1, 0]
        assert len(res_mixed.attempt_records[0]["stage_candidate_digests"]) == 2
        assert res_mixed.attempt_records[0]["selected_edges"] == [["h0", "root"]]

        # Import-only plan marks helper_call_requirement="inapplicable" and never claims verified.
        imp_specs = [
            StageSpec(name="root", prompt="isqrt", params=("i32",), result="i32"),
        ]
        imp_root = {
            "program_ir_version": 2,
            "export_name": "root",
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "call_import", "index": 0},
                    {"op": "return"},
                ],
            },
        }
        res_imp = exe.execute(
            "isqrt x",
            np.full((3, 8), 1.0, dtype=np.float32),
            param_types=("i32",),
            stage_synth_fn=lambda _s, _h: None,
            stage_candidates_fn=lambda _s, _h: [imp_root],
            flat_synth_fn=lambda: None,
            imports=[
                {
                    "module": "std.math",
                    "name": "isqrt",
                    "sig": {"params": ["i32"], "results": ["i32"]},
                }
            ],
            e2e_typed_cases=[
                {"args": [{"type": "i32", "value": 25}], "expect": {"type": "i32", "value": 5}}
            ],
            stage_specs_override=imp_specs,
            require_behavioral_verify=True,
        )
        assert res_imp.helper_call_requirement == "inapplicable"
        assert res_imp.helper_execution_status == "inapplicable"
        assert res_imp.helper_calls_verified is False

        # Single-stage pure plan (no local helpers) also marks helper_call_requirement="inapplicable".
        single_spec = [StageSpec(name="root", prompt="double x", params=("i32",), result="i32")]
        res_single = exe.execute(
            "2*x",
            np.full((3, 8), 1.0, dtype=np.float32),
            param_types=("i32",),
            stage_synth_fn=lambda _s, _h: None,
            stage_candidates_fn=lambda _s, _h: [h_good],
            flat_synth_fn=lambda: None,
            e2e_typed_cases=[
                {"args": [{"type": "i32", "value": 4}], "expect": {"type": "i32", "value": 8}}
            ],
            stage_specs_override=single_spec,
            require_behavioral_verify=True,
        )
        assert res_single.ok and res_single.used_decomposition
        assert res_single.helper_call_requirement == "inapplicable"
        assert res_single.static_target_present is None
        assert res_single.helper_execution_status == "inapplicable"
        assert res_single.helper_calls_verified is False


def test_p0b_search_order_reaches_helper_rank5_within_cap_32() -> None:
    model = _always_decompose_outliner()
    specs = [
        StageSpec(name="h0", prompt="scale x", params=("i32",), result="i32"),
        StageSpec(
            name="root",
            prompt="call h0 then add 1",
            params=("i32",),
            result="i32",
            depends_on=("h0",),
        ),
    ]
    # 8 distinct helpers; ONLY helper rank 5 (index 4, factor=2) paired with root rank 0 (add_k=1) passes!
    helpers_8 = [_helper_mul(10 + i) for i in range(8)]
    helpers_8[4] = _helper_mul(2)
    roots_8 = [_root_call_add(0, add_k=1 + j) for j in range(8)]
    e2e = [
        {"args": [{"type": "i32", "value": 3}], "expect": {"type": "i32", "value": 7}},
        {"args": [{"type": "i32", "value": 5}], "expect": {"type": "i32", "value": 11}},
    ]

    # Pure generator determinism check across all 3 orders.
    assert COMBINATION_ORDERS == ("product", "breadth_balanced", "best_first_rank")
    b1 = [
        r
        for r, _ in _iter_stage_combinations(
            [range(8), range(8)], order="breadth_balanced", max_combinations=32
        )
    ]
    b2 = [
        r
        for r, _ in _iter_stage_combinations(
            [range(8), range(8)], order="breadth_balanced", max_combinations=32
        )
    ]
    assert b1 == b2
    assert (4, 0) in b1

    with ManifoldClient() as mc:
        exe = CompositionalDagExecutor(model, mc, threshold=0.5)
        res_prod = exe.execute(
            "2*x+1",
            np.full((3, 8), 1.0, dtype=np.float32),
            param_types=("i32",),
            stage_synth_fn=lambda _s, _h: None,
            stage_candidates_fn=lambda sp, _h: helpers_8 if sp.name == "h0" else roots_8,
            flat_synth_fn=lambda: None,
            e2e_typed_cases=e2e,
            stage_specs_override=specs,
            max_stage_beam=8,
            max_combinations=32,
            require_behavioral_verify=True,
            combination_order="product",
        )
        assert res_prod.fallback_to_flat is True
        assert res_prod.search_coverage["distinct_stage_candidates_reached"]["h0"] == 4

        res_bb = exe.execute(
            "2*x+1",
            np.full((3, 8), 1.0, dtype=np.float32),
            param_types=("i32",),
            stage_synth_fn=lambda _s, _h: None,
            stage_candidates_fn=lambda sp, _h: helpers_8 if sp.name == "h0" else roots_8,
            flat_synth_fn=lambda: None,
            e2e_typed_cases=e2e,
            stage_specs_override=specs,
            max_stage_beam=8,
            max_combinations=32,
            require_behavioral_verify=True,
            combination_order="breadth_balanced",
            verify_helper_execution_runtime=True,
        )
        assert res_bb.ok and res_bb.used_decomposition is True
        assert res_bb.search_coverage["first_passing_stage_ranks"] == [4, 0]
        assert res_bb.helper_execution_status == "executed_all_cases"

        res_bf = exe.execute(
            "2*x+1",
            np.full((3, 8), 1.0, dtype=np.float32),
            param_types=("i32",),
            stage_synth_fn=lambda _s, _h: None,
            stage_candidates_fn=lambda sp, _h: helpers_8 if sp.name == "h0" else roots_8,
            flat_synth_fn=lambda: None,
            e2e_typed_cases=e2e,
            stage_specs_override=specs,
            max_stage_beam=8,
            max_combinations=32,
            require_behavioral_verify=True,
            combination_order="best_first_rank",
            verify_helper_execution_runtime=True,
        )
        assert res_bf.ok and res_bf.used_decomposition is True
        assert res_bf.search_coverage["first_passing_stage_ranks"] == [4, 0]
        assert (
            res_bf.search_coverage["combinations_evaluated"]
            <= res_bb.search_coverage["combinations_evaluated"]
        )
