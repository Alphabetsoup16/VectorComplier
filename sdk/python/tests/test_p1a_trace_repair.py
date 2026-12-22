"""CPU & live-Wasmtime tests for Issue #23 P1a bounded tracing and local repair."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from vectorcompiler.client import ManifoldClient
from vectorcompiler.trace_repair import (
    build_p1a_fixture_suite,
    localize_earliest_divergence,
    run_local_repair,
    trace_program_ir_execution,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EVAL_TOOL = REPO_ROOT / "mlx" / "tools" / "eval_p1a_trace_repair.py"
COMMITTED_JSON = REPO_ROOT / "benchmarks" / "results" / "p1a_trace_repair_vertical_slice.json"


def test_p1a_positive_mean_bug_a_vs_bug_b_separation_and_repair() -> None:
    fixtures = {f["fixture_id"]: f for f in build_p1a_fixture_suite()}
    bug_a = fixtures["posmean_bug_a_counter_on_nonpositive"]
    bug_b = fixtures["posmean_bug_b_div_by_length"]

    with ManifoldClient() as mc:
        # Both bugs return 2 on [2, -1, 6] and pass [2, 6] -> 4.
        for fx in (bug_a, bug_b):
            r_fail = mc.run(
                args=fx["public_cases"][0]["args"],
                ir=fx["ir_module"],
                memory_hex=fx["public_cases"][0]["memory_hex"],
            )
            r_pass = mc.run(
                args=fx["public_cases"][1]["args"],
                ir=fx["ir_module"],
                memory_hex=fx["public_cases"][1]["memory_hex"],
            )
            assert r_fail["result_i32"] == 2
            assert r_pass["result_i32"] == 4

        rep_a = run_local_repair(
            mc,
            {k: v for k, v in bug_a.items() if k != "hidden_cases"},
            strategy="trace_directed_repair",
        )
        rep_b = run_local_repair(
            mc,
            {k: v for k, v in bug_b.items() if k != "hidden_cases"},
            strategy="trace_directed_repair",
        )
        assert rep_a.repaired_public_passed and rep_a.evidence_status == "contract_tested"
        assert rep_b.repaired_public_passed and rep_b.evidence_status == "contract_tested"
        assert rep_a.localization is not None and rep_b.localization is not None
        assert rep_a.localization.discrepancy_kind == "count_advanced_on_nonpositive"
        assert rep_a.localization.earliest_logical_index == 1
        assert rep_a.applied_edit_kind == "accumulator_update"
        assert rep_b.localization.discrepancy_kind == "wrong_division_operand"
        assert rep_b.applied_edit_kind == "operand_binding"


def test_p1a_controls_ring_buffer_fidelity_and_hidden_isolation() -> None:
    fixtures = {f["fixture_id"]: f for f in build_p1a_fixture_suite()}
    clean = fixtures["posmean_control_clean"]
    rev = fixtures["posmean_control_equivalent_reverse"]
    two_bug = fixtures["posmean_control_two_bug_a_plus_b"]
    bug_a = fixtures["posmean_bug_a_counter_on_nonpositive"]

    with ManifoldClient() as mc:
        # Clean & equivalent controls make 0 edits.
        for fx in (clean, rev):
            r = run_local_repair(
                mc,
                {k: v for k, v in fx.items() if k != "hidden_cases"},
                strategy="trace_directed_repair",
            )
            assert r.initial_public_passed and r.edit_count_tried == 0 and r.trace_calls == 0

        # Equivalent reverse loop abstains on dev-oracle intermediate comparison.
        tr_fwd = trace_program_ir_execution(
            mc,
            clean["ir_module"],
            args=clean["public_cases"][0]["args"],
            memory_hex=clean["public_cases"][0]["memory_hex"],
            local_names=clean["local_names"],
            evidence_source="dev_oracle",
        )
        tr_rev = trace_program_ir_execution(
            mc,
            rev["ir_module"],
            args=rev["public_cases"][0]["args"],
            memory_hex=rev["public_cases"][0]["memory_hex"],
            local_names=rev["local_names"],
            evidence_source="dev_oracle",
        )
        assert tr_fwd.trace_matches_wasmtime and tr_rev.trace_matches_wasmtime
        fwd_states = [
            {k: int(v) for k, v in ev.observations.items() if isinstance(v, int)}
            for ev in tr_fwd.events
            if ev.event == "loop_iter"
        ]
        div_eq = localize_earliest_divergence(
            tr_rev,
            expected_value=clean["public_cases"][0]["expect"],
            dev_oracle_states=fwd_states,
            evidence_source="dev_oracle",
        )
        assert not div_eq.aligned
        assert div_eq.alignment_status == "unaligned_equivalent_order"

        # Two-bug fixture cannot be falsely passed by a single edit.
        r_two = run_local_repair(
            mc,
            {k: v for k, v in two_bug.items() if k != "hidden_cases"},
            strategy="trace_directed_repair",
        )
        assert not r_two.repaired_public_passed

        # Ring buffer enforces max_events and max_bytes without storing raw memory hex.
        tr_cap = trace_program_ir_execution(
            mc,
            bug_a["ir_module"],
            args=bug_a["public_cases"][0]["args"],
            memory_hex=bug_a["public_cases"][0]["memory_hex"],
            local_names=bug_a["local_names"],
            max_events=2,
            max_bytes=512,
        )
        assert tr_cap.truncated is True
        assert tr_cap.events_dropped > 0
        assert tr_cap.peak_bytes <= 512
        assert "memory_hex" not in json.dumps(tr_cap.to_dict())

        # Trace fidelity guard abstains when trace disagrees with Wasmtime.
        bad_tr = copy.deepcopy(tr_cap)
        object.__setattr__(bad_tr, "trace_matches_wasmtime", False)
        div_bad = localize_earliest_divergence(bad_tr, expected_value=4)
        assert not div_bad.aligned
        assert div_bad.alignment_status == "abstained_trace_mismatch"

        # Hidden-case rejection guard.
        with pytest.raises(ValueError, match="Isolation violation"):
            run_local_repair(mc, bug_a, strategy="trace_directed_repair")


def test_p1a_hidden_case_mutation_invariance_and_cli_determinism() -> None:
    fixtures = {f["fixture_id"]: f for f in build_p1a_fixture_suite()}
    bug_a = fixtures["posmean_bug_a_counter_on_nonpositive"]
    pub_only = {k: v for k, v in bug_a.items() if k != "hidden_cases"}
    with ManifoldClient() as mc:
        r1 = run_local_repair(mc, copy.deepcopy(pub_only), strategy="trace_directed_repair")
        r2 = run_local_repair(mc, copy.deepcopy(pub_only), strategy="trace_directed_repair")
        assert r1.to_dict() == r2.to_dict()

    assert COMMITTED_JSON.exists()
    committed = COMMITTED_JSON.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmpd:
        out_path = Path(tmpd) / "p1a.json"
        subprocess.run([sys.executable, str(EVAL_TOOL), "--out", str(out_path)], check=True)
        assert out_path.read_text(encoding="utf-8") == committed

    parsed = json.loads(committed)
    td = parsed["strategy_summary"]["trace_directed_repair"]
    assert td["localization_hits"] == 8 and td["localization_total"] == 8
    assert td["single_bug_hidden_solved"] == 8
    assert td["false_edits_on_clean_controls"] == 0
    assert td["new_wrong_accepts"] == 0
    assert (
        td["total_edits_tried"] < parsed["strategy_summary"]["current_repair"]["total_edits_tried"]
    )


def test_general_trace_repair_prioritizes_fuel_loop_bounds() -> None:
    from vectorcompiler.trace_repair import generate_general_local_edits, run_general_trace_repair

    # Infinite loop caused by wrong br_if comparator (`i32_lt_s` instead of `i32_ge_s`).
    fuel_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": ["i32"],
            "body": [
                {
                    "op": "block",
                    "body": [
                        {
                            "op": "loop",
                            "body": [
                                {"op": "local_get", "index": 1},
                                {"op": "local_get", "index": 0},
                                {"op": "i32_lt_s"},
                                {"op": "br_if", "depth": 1},
                                {"op": "local_get", "index": 1},
                                {"op": "i32_const", "value": 1},
                                {"op": "i32_add"},
                                {"op": "local_set", "index": 1},
                                {"op": "br", "depth": 0},
                            ],
                        }
                    ],
                },
                {"op": "local_get", "index": 1},
                {"op": "return"},
            ],
        },
    }
    edits_fuel = generate_general_local_edits(fuel_mod, trap_kind="trap_fuel", max_edits=8)
    assert edits_fuel
    assert edits_fuel[0].edit_kind == "loop_bound"

    with ManifoldClient() as mc:

        def _eval(mod: dict[str, object], cases: object) -> dict[str, object]:
            assert isinstance(cases, list)
            passed = 0
            trapped = False
            reason = ""
            first_fail: int | None = None
            from vectorcompiler.client import ManifoldError

            for idx, c in enumerate(cases):
                assert isinstance(c, dict)
                try:
                    r = mc.run(args=c["args"], ir=mod, fuel=2_000)
                except ManifoldError as exc:
                    if first_fail is None:
                        first_fail = idx
                    trapped = True
                    reason = str(exc)
                    continue
                if r.get("ok") and not r.get("trapped") and r.get("result_i32") == c["expect"]:
                    passed += 1
                else:
                    if first_fail is None:
                        first_fail = idx
                    if r.get("trapped"):
                        trapped = True
                        reason = str(r.get("trap_reason") or "out of fuel")
            return {
                "all_passed": passed == len(cases),
                "passed": passed,
                "trapped": trapped,
                "trap_reason": reason,
                "first_fail_idx": first_fail,
            }

        rep = run_general_trace_repair(
            _eval,
            fuel_mod,
            [{"args": [5], "expect": 5}, {"args": [0], "expect": 0}],
            strategy="trace_directed",
            max_edits=4,
            mc=mc,
            fuel=2_000,
        )
        assert rep["repaired_public_passed"] is True
        assert rep["edits_tried"] <= 4


def test_eval_p1a_frozen_sample_k_accepts_numpy_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib
    import types

    import numpy as np

    mlx_dir = str(Path(__file__).resolve().parents[3] / "mlx")
    if mlx_dir not in sys.path:
        sys.path.insert(0, mlx_dir)
    import eval_p1a_frozen_cloud as ep

    fake_torch = types.SimpleNamespace(no_grad=contextlib.nullcontext)
    fake_sft = types.SimpleNamespace(_repeat_kv=lambda x, _n: x, _rotate_half=lambda x: x)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "train_v40_sft_cloud", fake_sft)

    class _FakeHead:
        def _prefill_kv(self, _h_prompt: object, _sig_id: int) -> tuple[list[object], object, int]:
            # Exact numpy ndarray return type matching train_v40_sft_cloud._prefill_kv
            return [], np.array([0.1, 2.0, -0.5], dtype=np.float32), 4

    class _FakePool:
        def query_mask(
            self, _task: dict[str, object], tok_names: list[str], *, decode: bool = False
        ) -> tuple[list[int], dict[str, object] | None]:
            if decode:
                return [], {"tokens": list(tok_names)}
            return [1], None

    cands = ep._sample_k_candidates_gpu(
        _FakeHead(),
        None,
        0,
        {},
        _FakePool(),
        vocab_names=("noop", "return", "i32_add"),
        max_seq_len=4,
        k=3,
        seed=7,
    )
    assert len(cands) == 3
    assert all(c == {"tokens": ["return"]} for c in cands)

    # Bit-exact early stop on public pass stops after candidate 0 and preserves selection.
    calls: list[dict[str, object] | None] = []

    def _stop_on_pass(mod: dict[str, object] | None) -> bool:
        calls.append(mod)
        return mod == {"tokens": ["return"]}

    early = ep._sample_k_candidates_gpu(
        _FakeHead(),
        None,
        0,
        {},
        _FakePool(),
        vocab_names=("noop", "return", "i32_add"),
        max_seq_len=4,
        k=12,
        seed=7,
        stop_fn=_stop_on_pass,
    )
    assert len(early) == 1 and len(calls) == 1
    full_scored = [(m, {"passed": 4, "all_passed": True}) for m in cands]
    early_scored = [(m, {"passed": 4, "all_passed": True}) for m in early]
    assert ep._select_best_public(early_scored[:8]) == ep._select_best_public(full_scored[:8])
    assert ep._select_best_public(early_scored) == ep._select_best_public(full_scored)


def test_p01_coherent_mixed_case_aggregation_both_orders() -> None:
    from vectorcompiler.trace_repair import aggregate_case_outcomes

    # Order 1: case 0 wrong_output, case 1 fuel trap -> witness MUST be case 0 (not trapped!)
    m1 = aggregate_case_outcomes(
        [
            {"case_index": 0, "passed": False, "trapped": False, "expected": 4, "observed": 2},
            {"case_index": 1, "passed": False, "trapped": True, "trap_reason": "fuel exhausted"},
            {"case_index": 2, "passed": True, "expected": 1, "observed": 1},
        ]
    )
    assert m1["first_fail_idx"] == 0
    assert m1["trapped"] is False
    assert m1["trap_category"] == "none"
    assert m1["trap_reason"] == ""
    assert m1["any_case_trapped"] is True
    assert m1["wrong_output_count"] == 1
    assert m1["trapped_count"] == 1
    assert m1["trap_categories"] == {"trap_fuel": 1}

    # Order 2: case 0 fuel trap, case 1 oob trap, case 2 wrong_output -> witness MUST be case 0 trap_fuel
    m2 = aggregate_case_outcomes(
        [
            {"case_index": 0, "passed": False, "trapped": True, "trap_reason": "fuel exhausted"},
            {"case_index": 1, "passed": False, "trapped": True, "trap_reason": "out of bounds"},
            {"case_index": 2, "passed": False, "trapped": False, "expected": 9, "observed": 3},
        ]
    )
    assert m2["first_fail_idx"] == 0
    assert m2["trapped"] is True
    assert m2["trap_category"] == "trap_fuel"
    assert m2["trapped_count"] == 2
    assert m2["trap_categories"] == {"oob_memory": 1, "trap_fuel": 1}


def test_p01_strict_trace_fidelity_rejects_unsupported_and_mismatched_traps() -> None:
    from vectorcompiler.client import ManifoldError

    class _MockMc:
        def __init__(self, resp: dict[str, object] | Exception) -> None:
            self._resp = resp

        def run(self, **_kwargs: object) -> dict[str, object]:
            if isinstance(self._resp, Exception):
                raise self._resp
            return self._resp

    # 1. unsupported_op + mocked Wasmtime fuel trap MUST return trace_matches_wasmtime=False!
    unsup_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [{"op": "f32_const", "value": 1.0}, {"op": "return"}],
        },
    }
    tr_unsup = trace_program_ir_execution(
        _MockMc({"ok": False, "trapped": True, "trap_reason": "out of fuel"}),  # type: ignore[arg-type]
        unsup_mod,
        args=[1],
        include_site_coords=True,
    )
    assert tr_unsup.trace_matches_wasmtime is False
    assert tr_unsup.trace_status == "unavailable"
    assert tr_unsup.unavailable_reason == "unsupported_op"

    # 2. Transport error, missing result, and invalid module MUST be unavailable & False.
    ok_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [{"op": "local_get", "index": 0}, {"op": "return"}],
        },
    }
    tr_err = trace_program_ir_execution(
        _MockMc(ManifoldError("broken pipe transport")),  # type: ignore[arg-type]
        ok_mod,
        args=[7],
    )
    assert tr_err.trace_matches_wasmtime is False and tr_err.unavailable_reason == "transport_error"

    tr_miss = trace_program_ir_execution(
        _MockMc({"ok": True, "trapped": False}),  # type: ignore[arg-type]
        ok_mod,
        args=[7],
    )
    assert (
        tr_miss.trace_matches_wasmtime is False and tr_miss.unavailable_reason == "missing_result"
    )

    tr_inv = trace_program_ir_execution(
        _MockMc(ManifoldError("invalid module validation error")),  # type: ignore[arg-type]
        ok_mod,
        args=[7],
    )
    assert tr_inv.trace_matches_wasmtime is False and tr_inv.unavailable_reason == "invalid_module"

    # 3. Interpreter step limit + Wasmtime fuel trap MUST NOT infer matching termination!
    loop_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [{"op": "loop", "body": [{"op": "br", "depth": 0}]}, {"op": "return"}],
        },
    }
    tr_lim = trace_program_ir_execution(
        _MockMc({"ok": False, "trapped": True, "trap_reason": "fuel exhausted"}),  # type: ignore[arg-type]
        loop_mod,
        args=[0],
        fuel=10,
    )
    assert tr_lim.trace_matches_wasmtime is False
    assert tr_lim.unavailable_reason == "interpreter_limit"

    # 4. Non-i32 signature (i64 / f32) MUST NOT be silently coerced.
    i64_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i64"], "results": ["i64"]},
            "locals": [],
            "body": [{"op": "local_get", "index": 0}, {"op": "return"}],
        },
    }
    tr_i64 = trace_program_ir_execution(
        _MockMc({"ok": True, "trapped": False, "result_i32": 0}),  # type: ignore[arg-type]
        i64_mod,
        args=[{"type": "i64", "value": 5}],
    )
    assert tr_i64.trace_matches_wasmtime is False
    assert tr_i64.unavailable_reason == "unsupported_signature"


def test_p01_p02_cloud_adapter_spy_typed_cases_and_no_client_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vectorcompiler import trace_repair as tr_mod

    mlx_dir = str(Path(__file__).resolve().parents[3] / "mlx")
    if mlx_dir not in sys.path:
        sys.path.insert(0, mlx_dir)
    import eval_p1a_frozen_cloud as ep

    spy_calls: list[dict[str, object]] = []
    orig_trace = tr_mod.trace_program_ir_execution

    def _spy_trace(*args: object, **kwargs: object) -> object:
        spy_calls.append({"args": args, "kwargs": kwargs})
        return orig_trace(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(tr_mod, "trace_program_ir_execution", _spy_trace)

    bug_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_ge_s"},
                {"op": "return"},
            ],
        },
    }
    typed_pub = [
        {
            "args": [{"type": "i32", "value": 2}, {"type": "i32", "value": 2}],
            "expect": {"type": "i32", "value": 0},
        },
        {
            "args": [{"type": "i32", "value": 3}, {"type": "i32", "value": 2}],
            "expect": {"type": "i32", "value": 1},
        },
    ]
    typed_hid = [
        {
            "args": [{"type": "i32", "value": 7}, {"type": "i32", "value": 7}],
            "expect": {"type": "i32", "value": 0},
        }
    ]
    task = {
        "id": "spy_typed_i32_task",
        "family": "fam_a",
        "public_cases": typed_pub,
        "hidden_cases": typed_hid,
    }

    with ManifoldClient() as mc:

        def _eval_pub(mod: dict[str, object] | None, cases: object) -> dict[str, object]:
            assert isinstance(mod, dict) and isinstance(cases, list)
            rows = []
            for idx, c in enumerate(cases):
                assert isinstance(c, dict)
                r = mc.run(ir=mod, typed_args=c["args"], fuel=50_000)
                exp_v = c["expect"]["value"]
                got_v = (r.get("result_scalar") or {}).get("value")
                rows.append(
                    {
                        "case_index": idx,
                        "passed": bool(r.get("ok"))
                        and not bool(r.get("trapped"))
                        and got_v == exp_v,
                        "trapped": bool(r.get("trapped")),
                        "trap_reason": str(r.get("trap_reason") or ""),
                        "expected": exp_v,
                        "observed": got_v,
                    }
                )
            return tr_mod.aggregate_case_outcomes(rows)

        def _eval_hid(mod: dict[str, object] | None, cases: object) -> bool:
            return bool(_eval_pub(mod, cases)["all_passed"])

        # 1. With live client: spy proves tracer WAS entered on typed wrong_output witness!
        rec_on = ep.evaluate_p1a_task_arms(
            task,
            [(bug_mod, _eval_pub(bug_mod, typed_pub))],
            _eval_pub,
            _eval_hid,
            fam_to_split={"fam_a": "development"},
            mc=mc,
        )
        assert len(spy_calls) >= 1
        fn_t4 = rec_on["arm_results"]["equal_budget_bo8_plus_4_trace"]["funnel"]
        assert fn_t4["captured"] is True and fn_t4["fidelity_passed"] is True
        assert (
            rec_on["arm_results"]["equal_budget_bo8_plus_4_trace"]["repaired_public_passed"] is True
        )

        # 2. Without client: explicit skip_reason='missing_client', never silently relabeled!
        rec_off = ep.evaluate_p1a_task_arms(
            task,
            [(bug_mod, _eval_pub(bug_mod, typed_pub))],
            _eval_pub,
            _eval_hid,
            fam_to_split={"fam_a": "development"},
            mc=None,
        )
        fn_off = rec_off["arm_results"]["equal_budget_bo8_plus_4_trace"]["funnel"]
        assert fn_off["skip_reason"] == "missing_client" and fn_off["captured"] is False

        # 3. Hidden-case mutation invariance: mutating hidden_cases cannot change selected public repair!
        task_mut = copy.deepcopy(task)
        task_mut["hidden_cases"][0]["expect"]["value"] = 999
        rec_mut = ep.evaluate_p1a_task_arms(
            task_mut,
            [(bug_mod, _eval_pub(bug_mod, typed_pub))],
            _eval_pub,
            _eval_hid,
            fam_to_split={"fam_a": "development"},
            mc=mc,
        )
        assert rec_mut["public_status"] == rec_on["public_status"]
        assert (
            rec_mut["arm_results"]["equal_budget_bo8_plus_4_trace"]["applied_edit"]
            == rec_on["arm_results"]["equal_budget_bo8_plus_4_trace"]["applied_edit"]
        )


def test_p02_p12_general_trace_changes_ranking_and_structural_vs_local() -> None:
    from vectorcompiler.trace_repair import (
        aggregate_case_outcomes,
        compare_structural_vs_local_vs_resampling,
        run_general_trace_repair,
    )

    fixtures = {f["fixture_id"]: f for f in build_p1a_fixture_suite()}
    bug_a = fixtures["posmean_bug_a_counter_on_nonpositive"]
    bug_b = fixtures["posmean_bug_b_div_by_length"]
    clean = fixtures["posmean_control_clean"]
    two_bug = fixtures["posmean_control_two_bug_a_plus_b"]

    with ManifoldClient() as mc:

        def _eval_pub(mod: dict[str, object], cases: object) -> dict[str, object]:
            assert isinstance(cases, list)
            rows = []
            for idx, c in enumerate(cases):
                assert isinstance(c, dict)
                r = mc.run(args=c["args"], ir=mod, memory_hex=c.get("memory_hex"), fuel=50_000)
                ok = (
                    bool(r.get("ok"))
                    and not bool(r.get("trapped"))
                    and r.get("result_i32") == c["expect"]
                )
                rows.append(
                    {
                        "case_index": idx,
                        "passed": ok,
                        "trapped": bool(r.get("trapped")),
                        "trap_reason": str(r.get("trap_reason") or ""),
                        "expected": c["expect"],
                        "observed": r.get("result_i32"),
                    }
                )
            return aggregate_case_outcomes(rows)

        # Bug A and Bug B produce DIFFERENT earliest suspect sites & edit rankings on [2, -1, 6]!
        ra = run_general_trace_repair(
            _eval_pub,
            bug_a["ir_module"],
            bug_a["public_cases"],
            strategy="trace_directed",
            max_edits=4,
            mc=mc,
            local_names=bug_a["local_names"],
            task_kind="positive_mean",
            allow_structural_edits=True,
        )
        rb = run_general_trace_repair(
            _eval_pub,
            bug_b["ir_module"],
            bug_b["public_cases"],
            strategy="trace_directed",
            max_edits=4,
            mc=mc,
            local_names=bug_b["local_names"],
            task_kind="positive_mean",
            allow_structural_edits=True,
        )
        assert ra["repaired_public_passed"] is True
        assert rb["repaired_public_passed"] is True
        assert ra["divergence"]["site_path"] != rb["divergence"]["site_path"]
        assert ra["divergence"]["discrepancy_kind"] == "count_advanced_on_nonpositive"
        assert rb["divergence"]["discrepancy_kind"] == "wrong_division_operand"
        assert ra["funnel"]["ranking_changed"] is True

        # Trace-disabled control yields explicit skip_reason='trace_disabled'.
        r_dis = run_general_trace_repair(
            _eval_pub,
            bug_a["ir_module"],
            bug_a["public_cases"],
            strategy="trace_directed",
            max_edits=4,
            mc=mc,
            enable_trace=False,
        )
        assert r_dis["funnel"]["skip_reason"] == "trace_disabled" and r_dis["trace_used"] is False

        # Equal-cost comparison: structural region edit beats local-only without false edits!
        cmp_rep = compare_structural_vs_local_vs_resampling(
            mc, [bug_a, bug_b, clean, two_bug], budget=4
        )
        st_arm = cmp_rep["arms"]["structural_region_edit"]
        loc_arm = cmp_rep["arms"]["local_instruction_edit"]
        assert st_arm["false_edits"] == 0 and st_arm["regressions"] == 0
        assert st_arm["hidden_solved"] >= loc_arm["hidden_solved"]
        assert st_arm["avoided_synthesis"] == 2


def test_p01_out_of_range_i32_memory_fidelity_and_eviction_policy() -> None:
    from vectorcompiler.trace_repair import normalize_i32_public_case

    # 1. Out-of-range i32 integers MUST be rejected explicitly instead of silently wrapping.
    id_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [{"op": "local_get", "index": 0}, {"op": "return"}],
        },
    }
    assert normalize_i32_public_case(id_mod, {"args": [1 << 40], "expect": 0})[3] == (
        "unsupported_signature"
    )
    assert normalize_i32_public_case(
        id_mod, {"args": [{"type": "i32", "value": -(1 << 32)}], "expect": 0}
    )[3] == ("unsupported_signature")
    assert normalize_i32_public_case(id_mod, {"args": [-0x80000000], "expect": 0x7FFFFFFF})[3] == (
        "ok"
    )

    # 2. Observable linear-memory effect mismatch fails strict trace fidelity; exact match passes.
    store_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "memory_pages": 1,
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_store", "offset": 0},
                {"op": "local_get", "index": 1},
                {"op": "return"},
            ],
        },
    }

    class _MockMemMc:
        def __init__(self, mem_hex: str) -> None:
            self._mem_hex = mem_hex

        def run(self, **_kwargs: object) -> dict[str, object]:
            return {
                "ok": True,
                "trapped": False,
                "result_i32": 42,
                "memory_out_hex": self._mem_hex,
            }

    tr_bad_mem = trace_program_ir_execution(
        _MockMemMc("00000000"),  # type: ignore[arg-type]
        store_mod,
        args=[0, 42],
        memory_hex="00000000",
    )
    assert tr_bad_mem.trace_matches_wasmtime is False
    assert tr_bad_mem.unavailable_reason == "memory_effect_mismatch"

    with ManifoldClient() as mc:
        tr_ok_mem = trace_program_ir_execution(
            mc,
            store_mod,
            args=[0, 42],
            memory_hex="00000000",
        )
        assert tr_ok_mem.trace_matches_wasmtime is True

        # 3. Truncation policy accurately distinguishes tail-drop vs prefix ring eviction.
        fx = {f["fixture_id"]: f for f in build_p1a_fixture_suite()}[
            "posmean_bug_a_counter_on_nonpositive"
        ]
        tr_tail = trace_program_ir_execution(
            mc,
            fx["ir_module"],
            args=fx["public_cases"][0]["args"],
            memory_hex=fx["public_cases"][0]["memory_hex"],
            max_events=2,
            max_bytes=512,
            truncation_policy="drop_tail",
        )
        assert tr_tail.truncated is True and tr_tail.evicted_prefix_unknown is False

        tr_ring = trace_program_ir_execution(
            mc,
            fx["ir_module"],
            args=fx["public_cases"][0]["args"],
            memory_hex=fx["public_cases"][0]["memory_hex"],
            max_events=2,
            max_bytes=512,
            truncation_policy="ring_evict_prefix",
        )
        assert tr_ring.truncated is True and tr_ring.evicted_prefix_unknown is True


def test_p01_if_else_branch_frame_and_loop_break_parity() -> None:
    """`if_else` pushes a Wasm control frame: `br 0` exits the `if`, `br 1` breaks outer block/loop."""
    ir_mod = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": ["i32"],
            "body": [
                {
                    "op": "block",
                    "body": [
                        {
                            "op": "loop",
                            "body": [
                                {"op": "local_get", "index": 0},
                                {"op": "local_get", "index": 1},
                                {"op": "i32_le_s"},
                                {
                                    "op": "if_else",
                                    "then_body": [
                                        # br 0 exits only if_else; br 2 exits outer block!
                                        {"op": "br", "depth": 0},
                                        {"op": "i32_const", "value": 999},
                                        {"op": "local_set", "index": 1},
                                    ],
                                    "else_body": [],
                                },
                                {"op": "local_get", "index": 1},
                                {"op": "local_get", "index": 0},
                                {"op": "i32_ge_s"},
                                {
                                    "op": "if_else",
                                    "then_body": [{"op": "br", "depth": 2}],
                                    "else_body": [],
                                },
                                {"op": "local_get", "index": 1},
                                {"op": "i32_const", "value": 1},
                                {"op": "i32_add"},
                                {"op": "local_set", "index": 1},
                                {"op": "br", "depth": 0},
                            ],
                        }
                    ],
                },
                {"op": "local_get", "index": 1},
                {"op": "return"},
            ],
        },
    }
    # Also ensure an unmatched top-level br never crashes with raw _SignalBreak.
    bad_ir = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": [], "results": ["i32"]},
            "locals": [],
            "body": [{"op": "br", "depth": 0}, {"op": "i32_const", "value": 0}, {"op": "return"}],
        },
    }
    with ManifoldClient() as mc:
        tr = trace_program_ir_execution(mc, ir_mod, args=[4])
        assert tr.trace_matches_wasmtime is True
        assert tr.final_value == 4
        tr_bad = trace_program_ir_execution(mc, bad_ir, args=[])
        assert tr_bad.trace_matches_wasmtime is False
        assert tr_bad.unavailable_reason == "invalid_module"
