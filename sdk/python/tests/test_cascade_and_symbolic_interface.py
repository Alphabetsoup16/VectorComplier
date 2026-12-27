"""Synthetic unit tests for cascade routing, symbolic interface extraction, mask projection, and helper integrity."""

from __future__ import annotations

import pytest
from vectorcompiler import (
    CascadeResult,
    interface_from_public_cases,
    run_public_verified_cascade,
)
from vectorcompiler.helper_library import (
    HelperContract,
    HelperEvidence,
    VerifiedHelperLibrary,
)
from vectorcompiler.interface_extractor import infer_interface_from_prompt
from vectorcompiler.mask import _mask_import, _project_dependencies, _restore_helpers
from vectorcompiler.stage_conditioned import _above_mean_family, _filter_cap_sum_family


def _const_ir(val: int) -> dict[str, object]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [{"op": "i32_const", "value": val}, {"op": "return"}],
        },
    }


def test_public_verified_cascade_accepts_fast_and_falls_back() -> None:
    calls: list[str] = []
    cases = [{"args": [3], "expect": 7}]

    def _verify(out: dict[str, object], pub_cases: object) -> bool:
        ir_mod = out["ir"]  # type: ignore[index]
        body = ir_mod["func"]["body"]  # type: ignore[index]
        return body[0]["value"] == 7 and len(list(pub_cases)) == 1  # type: ignore[arg-type]

    def _fast_ok() -> dict[str, object]:
        calls.append("fast")
        return {"ir": _const_ir(7)}

    def _fallback_unused() -> dict[str, object]:
        calls.append("fallback")
        return {"ir": _const_ir(7)}

    res_ok = run_public_verified_cascade(
        {"prompt": "return 7"},
        fast_runner=lambda _req: _fast_ok(),
        fallback_runner=lambda _req: _fallback_unused(),
        public_cases=cases,
        verify_cases_fn=_verify,
    )
    assert isinstance(res_ok, CascadeResult)
    assert res_ok.selected_tier == "fast"
    assert res_ok.fallback_triggered is False
    assert calls == ["fast"]

    calls.clear()

    def _fast_bad() -> dict[str, object]:
        calls.append("fast")
        return {"ir": _const_ir(99)}

    def _fallback_ok() -> dict[str, object]:
        calls.append("fallback")
        return {"ir": _const_ir(7)}

    res_fb = run_public_verified_cascade(
        {"prompt": "return 7"},
        fast_runner=lambda _req: _fast_bad(),
        fallback_runner=lambda _req: _fallback_ok(),
        public_cases=cases,
        verify_cases_fn=_verify,
    )
    assert res_fb.selected_tier == "fallback"
    assert res_fb.fallback_triggered is True
    assert res_fb.fast_public_passed is False
    assert res_fb.fallback_public_passed is True
    assert calls == ["fast", "fallback"]


def test_symbolic_interface_and_public_cases() -> None:
    iface_slice = infer_interface_from_prompt(
        "Scan the i32 slice (ptr, len) and return the sum of positive entries."
    )
    assert iface_slice.has_memory is True
    assert iface_slice.param_types == ["i32", "i32"]

    iface_f32 = infer_interface_from_prompt(
        "Given two f32 values a and b, return the larger value."
    )
    assert iface_f32.param_types == ["f32", "f32"]
    assert iface_f32.result_type == "f32"

    iface_cases = interface_from_public_cases(
        [
            {
                "args": [{"type": "i32", "value": 1}, {"type": "i32", "value": 2}],
                "expect": {"type": "i32", "value": 3},
            }
        ],
    )
    assert iface_cases["param_types"] == ["i32", "i32"]
    assert iface_cases["result_type"] == "i32"


@pytest.mark.parametrize("wrapped", [True, False])
def test_cascade_selects_only_checked_ir(wrapped: bool) -> None:
    ir = _const_ir(7)
    output = {"ir": ir} if wrapped else dict(ir)
    output["wasm_bytes"] = b"unrelated Wasm"
    res = run_public_verified_cascade(
        None,
        fast_runner=lambda _: output,
        fallback_runner=lambda _: None,
        public_cases=[{"args": [3], "expect": 7}],
    )
    assert res.selected_tier == "fast"
    assert res.selected_output == ir
    assert res.fast_output is output
    assert res.verified_artifact is not None
    assert res.verified_artifact.verifier == "manifold_run"
    res.verified_artifact.ir["func"]["body"][0]["value"] = 9
    ir["func"]["body"][0]["value"] = 10
    assert res.selected_output == _const_ir(7)


def test_cascade_isolates_nested_evidence_and_attributes_both_failures() -> None:
    cases = [{"args": [{"type": "i32", "value": 3}], "expect": 7}]
    fast = {"ir": _const_ir(99), "wasm_bytes": b"unrelated Wasm"}

    def verify(out, public_cases):
        assert set(out) == {"ir"}
        assert public_cases[0]["args"][0]["value"] == 3
        if out["ir"]["func"]["body"][0]["value"] == 99:
            public_cases[0]["args"][0]["value"] = 0
            out["ir"]["func"]["body"][0]["value"] = 7
        return True

    res = run_public_verified_cascade(
        None,
        fast_runner=lambda _: fast,
        fallback_runner=lambda _: {"ir": _const_ir(7)},
        public_cases=cases,
        verify_cases_fn=verify,
    )
    assert res.selected_tier == "fallback"
    assert "custom verifier changed" in res.fast_error
    assert fast["ir"] == _const_ir(99)
    assert cases[0]["args"][0]["value"] == 3

    def fail(_):
        raise RuntimeError("fallback failure")

    res = run_public_verified_cascade(
        None,
        fast_runner=lambda _: fast,
        fallback_runner=fail,
        public_cases=cases,
    )
    assert res.selected_tier is None
    assert res.selected_output is None
    assert res.verified_artifact is None
    assert res.fast_output is fast
    assert res.fallback_output is None
    assert res.fast_error is None  # A mismatch is distinct from a verifier error.
    assert res.fallback_error == "runner: RuntimeError: fallback failure"


def test_cascade_compares_f32_at_wasm_width_and_distinguishes_signed_zero() -> None:
    ir = _const_ir(0)
    ir["func"]["sig"] = {"params": ["f32"], "results": ["f32"]}
    ir["func"]["body"] = [{"op": "local_get", "index": 0}, {"op": "return"}]
    res = run_public_verified_cascade(
        None,
        fast_runner=lambda _: ir,
        fallback_runner=lambda _: None,
        public_cases=[
            {"args": [{"type": "f32", "value": arg}], "expect": {"type": "f32", "value": exp}}
            for arg, exp in [(0.1, 0.1), (-0.0, -0.0)]
        ],
    )
    assert res.fast_public_passed, res.fast_error
    res = run_public_verified_cascade(
        None,
        fast_runner=lambda _: ir,
        fallback_runner=lambda _: b"unsupported Wasm",
        public_cases=[{"args": [{"type": "f32", "value": -0.0}], "expect": 0.0}],
    )
    assert res.selected_output is None
    assert not res.fast_public_passed
    assert "candidate does not contain Program IR" in res.fallback_error


def test_cascade_uses_runtime_memory_prefix_assertion() -> None:
    ir = dict(_const_ir(7), memory_pages=1)
    case = {
        "args": [3],
        "expect": 7,
        "memory_hex": "aabbccdd",
        "read_memory_len": 4,
        "expect_memory_hex": "AABB",
    }
    res = run_public_verified_cascade(
        None,
        fast_runner=lambda _: ir,
        fallback_runner=lambda _: None,
        public_cases=[case],
    )
    assert res.fast_public_passed, res.fast_error
    res = run_public_verified_cascade(
        None,
        fast_runner=lambda _: ir,
        fallback_runner=lambda _: None,
        public_cases=[dict(case, expect_memory_hex="AABB00")],
    )
    assert res.selected_output is None
    assert "linear memory prefix mismatch" in res.fast_error


def test_mask_import_projection_and_helper_restoration() -> None:
    compact = _mask_import(
        {
            "module": "env",
            "name": "hook",
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
        }
    )
    assert compact == {"module": "env", "name": "hook", "params": 2, "result": "i32"}

    with pytest.raises(ValueError, match="i32 parameters"):
        _mask_import(
            {
                "module": "env",
                "name": "bad",
                "sig": {"params": ["f32"], "results": ["i32"]},
            }
        )

    helper_full = {
        "sig": {"params": ["i32"], "results": ["i32"]},
        "locals": [],
        "body": [{"op": "local_get", "index": 0}, {"op": "return"}],
    }
    req: dict[str, object] = {
        "mode": "typed_wasm",
        "imports": [
            {
                "module": "env",
                "name": "hook",
                "sig": {"params": ["i32"], "results": ["i32"]},
            }
        ],
        "helpers": [helper_full],
    }
    _project_dependencies(req)
    assert req["helpers"] == [helper_full["sig"]]
    mod: dict[str, object] = {"helpers": [{"sig": helper_full["sig"], "body": []}]}
    _restore_helpers(mod, [helper_full])
    assert mod["helpers"] == [helper_full]

    with pytest.raises(ValueError, match="requires a body"):
        _restore_helpers(mod, [{"sig": helper_full["sig"]}])


def test_helper_library_rejects_mutated_local_ir() -> None:
    ir_mod = _const_ir(11)
    contract = HelperContract(
        role="const_helper",
        param_types=("i32",),
        result_type="i32",
        param_roles=("x",),
        numeric_semantics="i32_wrapping",
    )
    lib = VerifiedHelperLibrary(mode="enabled")
    entry = lib.register_local_ir(
        name="const_11",
        contract=contract,
        evidence=HelperEvidence(status="formal_proved"),
        ir_module=ir_mod,
    )
    assert lib.lookup_explicit("const_helper", expected_contract=contract).matched is True

    # Mutate nested IR dict stored inside the frozen entry; integrity check must fail closed.
    assert entry.ir_module is not None
    entry.ir_module["func"]["body"][0]["value"] = 999
    res = lib.lookup_explicit("const_helper", expected_contract=contract)
    assert res.matched is False
    assert res.reason == "helper_integrity_failed"


def test_stage_conditioned_wrapping_and_precondition() -> None:
    above = _above_mean_family()
    assert len(above["public_cases"]) > 0
    assert above["overflow_policy"] == "i32_wrapping"

    fcap = _filter_cap_sum_family()
    assert fcap.get("cap_equivalence_precondition") == "cap >= 0"


def test_cascade_batch_preserves_all_assertions_and_bounds_requests() -> None:
    from vectorcompiler import ManifoldClient

    ir = _const_ir(7)
    cases = [{"args": [i], "expect": 7} for i in range(65)]
    with ManifoldClient() as client:

        def check(rows):
            return run_public_verified_cascade(
                None,
                fast_runner=lambda _: ir,
                fallback_runner=lambda _: None,
                public_cases=rows,
                client=client,
            ).fast_public_passed

        assert check(cases)
        for idx in (0, 63, 64):
            bad = cases.copy()
            bad[idx] = {"args": [idx], "expect": 9}
            assert not check(bad)
        trap = _const_ir(7)
        trap["func"]["body"] = [
            {"op": "i32_const", "value": 7},
            {"op": "local_get", "index": 0},
            {"op": "i32_div_s"},
            {"op": "return"},
        ]
        result = run_public_verified_cascade(
            None,
            fast_runner=lambda _: trap,
            fallback_runner=lambda _: ir,
            public_cases=[{"args": [1], "expect": 7}, {"args": [0], "expect": 7}],
            client=client,
        )
        assert result.selected_tier == "fallback"


@pytest.mark.parametrize("reorder", [False, True])
def test_cascade_batch_rejects_incomplete_or_reordered_evidence(reorder) -> None:
    class Recorder:
        def __init__(self):
            self.lengths = []

        def run(self, *, cases, **kwargs):
            self.lengths.append(len(cases))
            rows = [
                dict(index=i, ok=True, matched_expect=True, result_i32=7) for i in range(len(cases))
            ]
            if reorder:
                rows.reverse()
            return dict(ok=True, batch_results=rows if len(cases) == 64 else [])

    mc = Recorder()
    result = run_public_verified_cascade(
        None,
        fast_runner=lambda _: _const_ir(7),
        fallback_runner=lambda _: None,
        public_cases=[{"args": [i], "expect": 7} for i in range(65)],
        client=mc,
    )
    assert mc.lengths == ([64] if reorder else [64, 1])
    assert result.selected_output is None


def test_cascade_batch_matches_serial_runtime_across_chunk_boundary() -> None:
    from vectorcompiler import ManifoldClient

    with ManifoldClient() as client:

        def accepts(cases):
            return run_public_verified_cascade(
                None,
                fast_runner=lambda _: {"ir": _const_ir(7)},
                fallback_runner=lambda _: None,
                public_cases=cases,
                client=client,
            ).fast_public_passed

        for mismatch in (None, 0, 64):
            cases = [{"args": [i], "expect": 7 + (i == mismatch)} for i in range(65)]
            assert accepts(cases) == all(accepts([case]) for case in cases) == (mismatch is None)
