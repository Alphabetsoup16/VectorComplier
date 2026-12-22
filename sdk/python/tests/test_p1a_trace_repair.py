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
