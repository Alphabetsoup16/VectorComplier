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
