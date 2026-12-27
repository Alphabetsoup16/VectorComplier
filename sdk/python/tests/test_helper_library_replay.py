"""Tests for Issue #22 PR B: stable helper identity, off-by-default library, and live replay."""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from vectorcompiler.client import ManifoldClient
from vectorcompiler.dag_outliner import (
    CompositionalDagExecutor,
    DagOutlinePrediction,
    StageSpec,
)
from vectorcompiler.helper_library import (
    BUILTIN_STD_MANIFEST,
    HelperContract,
    HelperEvidence,
    VerifiedHelperLibrary,
    compute_helper_semantic_id,
    compute_ir_sha256,
    verify_helper_actually_executed,
)


class _AlwaysDecomposeOutliner:
    """Minimal stub matching `LearnedWavefrontOutliner.predict` for deterministic tests."""

    def predict(self, _h_split: Any, *, threshold: float = 0.5) -> DagOutlinePrediction:
        return DagOutlinePrediction(
            decompose_prob=1.0,
            should_decompose=True,
            topology="leaf_chain_2",
            topology_probs={"leaf_chain_2": 1.0},
            stage_count=2,
            confidence=1.0,
        )


def _has_all_ir() -> dict[str, Any]:
    """Pure IR: ((user_mask & required_mask) == required_mask)."""
    return {
        "program_ir_version": 2,
        "export_name": "has_all",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_and"},
                {"op": "local_get", "index": 1},
                {"op": "i32_eq"},
                {"op": "return"},
            ],
        },
    }


def _has_all_contract() -> HelperContract:
    return HelperContract(
        role="bitmask.has_all",
        param_types=("i32", "i32"),
        result_type="i32",
        param_roles=("user_mask", "required_mask"),
        numeric_semantics="bool_i32_01",
        effect_class="pure",
        contract_version=1,
        portable=True,
        allowed_imports=(),
    )


def _workflow_a_root_ir() -> dict[str, Any]:
    """Workflow A returns has_all(user_mask, required_mask) directly."""
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "call_local", "index": 0},
                {"op": "return"},
            ],
        },
    }


def _workflow_b_root_ir() -> dict[str, Any]:
    """Workflow B branches: if has_all(u, r) { then_v } else { else_v }."""
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32", "i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "call_local", "index": 0},
                {
                    "op": "if_else",
                    "result": "i32",
                    "then_body": [{"op": "local_get", "index": 2}],
                    "else_body": [{"op": "local_get", "index": 3}],
                },
                {"op": "return"},
            ],
        },
    }


def test_builtin_std_manifest_matches_rust_host_registrations() -> None:
    assert len(BUILTIN_STD_MANIFEST) == 28
    host_rs = (
        Path(__file__).resolve().parents[3] / "crates" / "vc-verify" / "src" / "host.rs"
    ).read_text(encoding="utf-8")
    pattern = re.compile(r'reg\.register_i32\(\s*"([^"]+)",\s*"([^"]+)",', re.MULTILINE)
    rust_keys = {f"{mod}::{name}" for mod, name in pattern.findall(host_rs)}
    manifest_keys = {entry.builtin_export for entry in BUILTIN_STD_MANIFEST}
    assert len(rust_keys) == 28
    assert manifest_keys == rust_keys
    assert all(not e.contract.portable for e in BUILTIN_STD_MANIFEST)
    assert all(e.provider_kind == "builtin_import" for e in BUILTIN_STD_MANIFEST)

    bps = next(e for e in BUILTIN_STD_MANIFEST if e.builtin_export == "std.signal::bps_mul")
    assert bps.contract.numeric_semantics == "i64_widened_trunc_i32"


def test_cross_restart_replay_workflow_a_to_b_live_wasmtime() -> None:
    helper_ir = _has_all_ir()
    contract = _has_all_contract()
    evidence = HelperEvidence(
        status="contract_tested",
        tests_total=4,
        tests_passed=4,
        checker_version="pytest-contract-v1",
        test_set_id="has_all_4",
    )

    with tempfile.TemporaryDirectory() as tmpd:
        snap = Path(tmpd) / "helpers.json"

        # Session 1: verify & persist helper + whole-program cache entry for Workflow A.
        lib_a = VerifiedHelperLibrary(mode="enabled", namespace="app")
        entry = lib_a.register_local_ir(
            name="has_all",
            contract=contract,
            evidence=evidence,
            ir_module=helper_ir,
            canonical_key="(eq (and p0 p1) p1)",
        )
        assert entry.semantic_id.startswith("hlp_") and len(entry.semantic_id) == 20
        assert entry.ir_sha256 == compute_ir_sha256(helper_ir)
        lib_a.save_snapshot(snap)
        whole_program_cache = {"workflow_a_sig": _workflow_a_root_ir()}

        # Session 2: fresh instance simulating process restart.
        lib_b = VerifiedHelperLibrary(mode="enabled", namespace="app")
        assert lib_b.load_snapshot(snap)

        # Workflow B has a whole-program miss.
        whole_hit = "workflow_b_sig" in whole_program_cache
        assert not whole_hit

        helper_synth_calls = 0

        def _synth_helper_should_not_run() -> dict[str, Any]:
            nonlocal helper_synth_calls
            helper_synth_calls += 1
            return helper_ir

        helper_stage, match = lib_b.build_stage_with_helper(
            stage_name="has_all",
            prompt="check all required bits set",
            expected_contract=contract,
            require_portable=True,
            synth_callback=_synth_helper_should_not_run,
        )
        assert match.matched
        assert not match.shadow_only
        assert match.entry is not None
        assert match.entry.semantic_id == entry.semantic_id
        assert helper_stage is not None
        assert helper_stage.fixed_ir is not None
        assert helper_synth_calls == 0
        assert lib_b.stats.helper_hits == 1
        assert lib_b.stats.helper_synth_skipped == 1
        assert lib_b.stats.fallbacks == 0

        wf_a_root = _workflow_a_root_ir()
        wf_b_root = _workflow_b_root_ir()
        assert wf_a_root["func"] != wf_b_root["func"]

        root_stage_b = StageSpec(
            name="run",
            prompt="select then_v if has_all(u, r) else else_v",
            params=("i32", "i32", "i32", "i32"),
            result="i32",
            depends_on=("has_all",),
            fixed_ir=wf_b_root,
        )

        # Fresh inputs including required_mask=0, high bit 0x80000000 (-2147483648), swapped args.
        fresh_cases: list[list[Any]] = [
            [[0b1111, 0, 11, 99], 11],
            [[-2147483648, -2147483648, 7, 3], 7],  # 0x80000000 exact match
            [[0x7FFFFFFF, -2147483648, 7, 3], 3],  # missing high bit
            [[0b0010, 0b1010, 100, 200], 200],  # swapped args negative
            [[0b1010, 0b0010, 100, 200], 100],  # swapped args positive
        ]

        with ManifoldClient() as mc:
            exe = CompositionalDagExecutor(_AlwaysDecomposeOutliner(), mc)  # type: ignore[arg-type]
            exec_res = exe.execute(
                "branch on has_all",
                np.zeros((1, 8), dtype=np.float32),
                param_types=("i32", "i32", "i32", "i32"),
                result_type="i32",
                stage_synth_fn=lambda _sp, _h: None,
                flat_synth_fn=lambda: None,
                e2e_cases=fresh_cases,
                stage_specs_override=[helper_stage, root_stage_b],
                require_behavioral_verify=True,
                require_helper_call=True,
            )
            assert exec_res.ok, exec_res.reason
            assert exec_res.used_decomposition
            assert not exec_res.fallback_to_flat
            assert exec_res.e2e_verified
            assert exec_res.helper_calls_verified
            assert exec_res.ir_module is not None

            assert verify_helper_actually_executed(
                mc,
                exec_res.ir_module,
                fresh_cases,
                helper_func_index=0,
                require_all_cases=True,
            )


def test_negative_contracts_evidence_and_dead_call_trap() -> None:
    lib = VerifiedHelperLibrary(mode="enabled", namespace="default")
    has_all_c = _has_all_contract()
    lib.register_local_ir(
        name="has_all",
        contract=has_all_c,
        evidence=HelperEvidence(status="contract_tested", tests_total=4, tests_passed=4),
        ir_module=_has_all_ir(),
    )

    # Reject incompatible "any_bit" role.
    any_bit_c = HelperContract(
        role="bitmask.any_bit",
        param_types=("i32", "i32"),
        result_type="i32",
        param_roles=("user_mask", "required_mask"),
        numeric_semantics="bool_i32_01",
    )
    res_role = lib.lookup_explicit("bitmask.any_bit", expected_contract=any_bit_c)
    assert not res_role.matched

    # Reject numeric_semantics mismatch on same role.
    bad_sem_c = HelperContract(
        role="bitmask.has_all",
        param_types=("i32", "i32"),
        result_type="i32",
        param_roles=("user_mask", "required_mask"),
        numeric_semantics="i32_wrapping",
    )
    res_sem = lib.lookup_explicit("bitmask.has_all", expected_contract=bad_sem_c)
    assert not res_sem.matched
    assert res_sem.reason == "numeric_semantics_mismatch"
    assert lib.stats.helper_rejected_contract == 1

    # Reject non-promotable evidence tiers.
    bad_evidences = [
        HelperEvidence(status="observed_probes", tests_total=4, tests_passed=4),
        HelperEvidence(status="untested", tests_total=0, tests_passed=0),
        HelperEvidence(status="failed", tests_total=4, tests_passed=2),
        HelperEvidence(status="contract_tested", tests_total=0, tests_passed=0),
    ]
    for idx, bad_ev in enumerate(bad_evidences):
        ev_lib = VerifiedHelperLibrary(mode="enabled", namespace="default")
        ev_lib.register_local_ir(
            name=f"bad_{idx}",
            contract=has_all_c,
            evidence=bad_ev,
            ir_module=_has_all_ir(),
        )
        m = ev_lib.lookup_explicit("bitmask.has_all", expected_contract=has_all_c)
        assert not m.matched
        assert "evidence_not_promotable" in m.reason
        assert ev_lib.stats.helper_rejected_evidence == 1

    # Dead/unreachable call_local trap: if (0) { drop(call_local 0); } return 42;
    dead_call_mod: dict[str, Any] = {
        "program_ir_version": 2,
        "export_name": "run",
        "helpers": [
            {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": [],
                "body": _has_all_ir()["func"]["body"],
            }
        ],
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "i32_const", "value": 0},
                {
                    "op": "if_else",
                    "then_body": [
                        {"op": "local_get", "index": 0},
                        {"op": "local_get", "index": 1},
                        {"op": "call_local", "index": 0},
                        {"op": "drop"},
                    ],
                    "else_body": [],
                },
                {"op": "i32_const", "value": 42},
                {"op": "return"},
            ],
        },
    }
    with ManifoldClient() as mc:
        assert not verify_helper_actually_executed(
            mc,
            dead_call_mod,
            [[[1, 1], 42], [[0, 1], 42]],
            helper_func_index=0,
        )


def test_mode_gating_disabled_and_shadow() -> None:
    contract = _has_all_contract()
    ev = HelperEvidence(status="contract_tested", tests_total=4, tests_passed=4)

    # Disabled (default): never looks up or hits.
    disabled = VerifiedHelperLibrary()
    assert disabled.mode == "disabled"
    disabled.register_local_ir(
        name="has_all", contract=contract, evidence=ev, ir_module=_has_all_ir()
    )
    d_res = disabled.lookup_explicit("bitmask.has_all", expected_contract=contract)
    assert not d_res.matched
    assert d_res.reason == "mode_disabled"
    assert disabled.stats.helper_lookups == 0

    # Shadow: records shadow_hits, shadow_only=True, still invokes synth callback.
    shadow = VerifiedHelperLibrary(mode="shadow")
    shadow.register_local_ir(
        name="has_all", contract=contract, evidence=ev, ir_module=_has_all_ir()
    )
    called = 0

    def _fallback() -> dict[str, Any]:
        nonlocal called
        called += 1
        return _has_all_ir()

    _spec, s_res = shadow.build_stage_with_helper(
        stage_name="has_all",
        prompt="has all",
        expected_contract=contract,
        synth_callback=_fallback,
    )
    assert s_res.matched
    assert s_res.shadow_only
    assert shadow.stats.shadow_hits == 1
    assert shadow.stats.helper_hits == 0
    assert called == 1


def test_builtin_import_path_and_bps_mul_domain_trap() -> None:
    lib = VerifiedHelperLibrary(mode="enabled", namespace="builtin")
    assert lib.register_builtin_manifest(namespace="builtin") == 28

    bps_wrapping = HelperContract(
        role="std.signal::bps_mul",
        param_types=("i32", "i32"),
        result_type="i32",
        param_roles=("val", "bps"),
        numeric_semantics="i32_wrapping",
        effect_class="pure",
        portable=False,
        allowed_imports=("std.signal::bps_mul",),
    )
    res_wrap = lib.lookup_explicit(
        "std.signal::bps_mul", expected_contract=bps_wrapping, require_portable=False
    )
    assert not res_wrap.matched
    assert res_wrap.reason == "numeric_semantics_mismatch"

    bps_widened = HelperContract(
        role="std.signal::bps_mul",
        param_types=("i32", "i32"),
        result_type="i32",
        param_roles=("val", "bps"),
        numeric_semantics="i64_widened_trunc_i32",
        effect_class="pure",
        portable=False,
        allowed_imports=("std.signal::bps_mul",),
    )
    # Declined when caller requires portable local helper.
    spec_p, res_p = lib.build_stage_with_helper(
        stage_name="bps_mul",
        prompt="basis points mul",
        expected_contract=bps_widened,
        require_portable=True,
    )
    assert spec_p is None
    assert not res_p.matched

    # Matched on explicit non-portable builtin import route.
    spec_b, res_b = lib.build_stage_with_helper(
        stage_name="bps_mul",
        prompt="basis points mul",
        expected_contract=bps_widened,
        require_portable=False,
    )
    assert res_b.matched and res_b.entry is not None
    assert res_b.entry.provider_kind == "builtin_import"
    assert spec_b is not None and spec_b.fixed_ir is None

    # Live Wasmtime execution confirms widened i64 gives 300_000 (NOT wrapping i32 -129_496).
    bps_mod: dict[str, Any] = {
        "program_ir_version": 2,
        "export_name": "run",
        "imports": [
            {
                "module": "std.signal",
                "name": "bps_mul",
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            }
        ],
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "call_import", "index": 0},
                {"op": "return"},
            ],
        },
    }
    with ManifoldClient() as mc:
        run_res = mc.run(args=[1_000_000, 3_000], ir=bps_mod, link_builtin=True)
        assert run_res.get("ok"), run_res
        assert run_res.get("result_i32") == 300_000
        assert run_res.get("result_i32") != -129_496


def test_tenant_isolation_corruption_rollback_and_limits() -> None:
    contract = _has_all_contract()
    ev = HelperEvidence(status="contract_tested", tests_total=4, tests_passed=4)

    lib = VerifiedHelperLibrary(mode="enabled", namespace="tenant_a")
    lib.register_local_ir(
        name="has_all",
        contract=contract,
        evidence=ev,
        ir_module=_has_all_ir(),
        namespace="tenant_a",
    )
    assert lib.lookup_explicit(
        "bitmask.has_all", expected_contract=contract, namespace="tenant_a"
    ).matched
    assert not lib.lookup_explicit(
        "bitmask.has_all", expected_contract=contract, namespace="tenant_b"
    ).matched

    # Snapshot gen-1 -> gen-2 -> corrupt primary -> automatic rollback to gen-1 .prev.json.
    with tempfile.TemporaryDirectory() as tmpd:
        snap = Path(tmpd) / "lib.json"
        lib.save_snapshot(snap)
        gen1 = lib.generation_id

        extra_c = HelperContract(
            role="math.inc",
            param_types=("i32",),
            result_type="i32",
            param_roles=("x",),
            numeric_semantics="i32_wrapping",
        )
        inc_ir = {
            "program_ir_version": 2,
            "export_name": "inc",
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
            },
        }
        lib.register_local_ir(name="inc", contract=extra_c, evidence=ev, ir_module=inc_ir)
        lib.save_snapshot(snap)
        assert Path(f"{snap}.prev.json").exists()

        # Corrupt primary snapshot.
        snap.write_text("{corrupt json", encoding="utf-8")
        reloaded = VerifiedHelperLibrary(mode="enabled", namespace="tenant_a")
        assert reloaded.load_snapshot(snap, fallback_to_prev=True)
        assert reloaded.generation_id == gen1
        assert reloaded.stats.snapshot_rollbacks == 1
        assert reloaded.entry_count == 1

        # Tampered ir_sha256 without fallback must raise.
        raw_obj = json.loads(Path(f"{snap}.prev.json").read_text(encoding="utf-8"))
        raw_obj["entries"][0]["ir_module"]["func"]["body"][0]["index"] = 1
        tampered = Path(tmpd) / "tampered.json"
        tampered.write_text(json.dumps(raw_obj), encoding="utf-8")
        with pytest.raises(ValueError, match="ir_sha256 mismatch"):
            VerifiedHelperLibrary(mode="enabled").load_snapshot(tampered, fallback_to_prev=False)

    # Hard limits grid: max_entries in (0, 16, 64, 256).
    for cap in (0, 16, 64, 256):
        bounded = VerifiedHelperLibrary(mode="enabled", max_entries=cap)
        if cap == 0:
            with pytest.raises(ValueError, match="max_entries exceeded"):
                bounded.register_local_ir(
                    name="has_all", contract=contract, evidence=ev, ir_module=_has_all_ir()
                )
        else:
            for i in range(cap):
                c_i = HelperContract(
                    role=f"math.add_{i}",
                    param_types=("i32",),
                    result_type="i32",
                    param_roles=("x",),
                    numeric_semantics="i32_wrapping",
                )
                ir_i = {
                    "program_ir_version": 2,
                    "export_name": f"add_{i}",
                    "func": {
                        "sig": {"params": ["i32"], "results": ["i32"]},
                        "locals": [],
                        "body": [
                            {"op": "local_get", "index": 0},
                            {"op": "i32_const", "value": i},
                            {"op": "i32_add"},
                            {"op": "return"},
                        ],
                    },
                }
                bounded.register_local_ir(
                    name=f"add_{i}", contract=c_i, evidence=ev, ir_module=ir_i
                )
            assert bounded.entry_count == cap
            c_overflow = HelperContract(
                role="math.overflow",
                param_types=("i32",),
                result_type="i32",
                param_roles=("x",),
                numeric_semantics="i32_wrapping",
            )
            with pytest.raises(ValueError, match="max_entries exceeded"):
                bounded.register_local_ir(
                    name="overflow",
                    contract=c_overflow,
                    evidence=ev,
                    ir_module=_has_all_ir(),
                    canonical_key="overflow_key",
                )

    # Confirm compute_helper_semantic_id determinism.
    sid1 = compute_helper_semantic_id("k", contract, ir_version=2)
    sid2 = compute_helper_semantic_id("k", contract, ir_version=2)
    assert sid1 == sid2 and sid1.startswith("hlp_") and len(sid1) == 20


def test_helper_preconditions_are_required_before_synthesis_is_skipped() -> None:
    unrestricted = _has_all_contract()
    restricted = replace(unrestricted, preconditions=("x >= 0", "y >= 0"))
    ir = _has_all_ir()
    lib = VerifiedHelperLibrary(mode="enabled")
    lib.register_local_ir(
        name="helper",
        contract=restricted,
        evidence=HelperEvidence(status="formal_proved"),
        ir_module=ir,
    )
    synthesized = []

    def synth():
        synthesized.append(True)
        return ir

    spec, result = lib.build_stage_with_helper(
        stage_name="run",
        prompt="has all bits",
        expected_contract=unrestricted,
        synth_callback=synth,
    )
    assert spec is not None
    assert result.reason == "preconditions_mismatch"
    assert synthesized == [True]
    reordered = replace(restricted, preconditions=("  y >= 0 ", "x >= 0"))
    matched = lib.lookup_explicit(restricted.role, expected_contract=reordered)
    assert matched.matched
    assert matched.evidence_source == "registration"


def test_default_helper_identity_includes_dependencies_and_memory() -> None:
    root = _has_all_ir()
    root["func"]["body"] = [{"op": "call_local", "index": 0}, {"op": "return"}]
    dep = {"sig": {"params": [], "results": ["i32"]}, "locals": []}

    def module(value: int, pages: int):
        return dict(
            root,
            memory_pages=pages,
            helpers=[
                dict(
                    dep,
                    body=[
                        {"op": "i32_const", "value": value},
                        {"op": "return"},
                    ],
                )
            ],
        )

    lib = VerifiedHelperLibrary(mode="enabled")
    params = dict(contract=_has_all_contract(), evidence=HelperEvidence(status="formal_proved"))
    first = lib.register_local_ir(name="one", ir_module=module(7, 1), **params)
    second = lib.register_local_ir(name="two", ir_module=module(9, 1), **params)
    third = lib.register_local_ir(name="three", ir_module=module(7, 2), **params)
    assert len({first.semantic_id, second.semantic_id, third.semantic_id}) == 3
    assert first.semantic_id.startswith("hlp_v2_")
    assert lib.entry_count == 3


def test_conflicting_helper_id_requires_explicit_replacement_and_legacy_ids_load(tmp_path) -> None:
    lib = VerifiedHelperLibrary(mode="enabled")
    params = dict(
        name="has_all",
        contract=_has_all_contract(),
        evidence=HelperEvidence(status="formal_proved"),
        canonical_key="legacy",
    )
    first = lib.register_local_ir(ir_module=_has_all_ir(), **params)
    changed = dict(_has_all_ir(), memory_pages=1)
    with pytest.raises(ValueError, match="conflicting content"):
        lib.register_local_ir(ir_module=changed, **params)
    assert lib.list_entries() == [first]
    replacement = lib.register_local_ir(ir_module=changed, replace=True, **params)
    assert replacement.semantic_id == first.semantic_id
    assert replacement.ir_sha256 != first.ir_sha256

    path = lib.save_snapshot(tmp_path / "library.json")
    original = json.loads(path.read_text())
    original["schema_version"] = 1
    path.write_text(json.dumps(original))
    loaded = VerifiedHelperLibrary(mode="enabled")
    assert loaded.load_snapshot(path)
    assert loaded.list_entries() == [replacement]

    original["entries"].append(original["entries"][0])
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="duplicate semantic_id"):
        loaded.load_snapshot(path, fallback_to_prev=False)
    assert loaded.list_entries() == [replacement]
