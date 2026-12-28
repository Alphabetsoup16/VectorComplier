"""Unit tests for capability firewall, proof-scope-safe caches, and pooled runner gating."""

from __future__ import annotations

from pathlib import Path

import pytest
from vectorcompiler.artifact_security import (
    AuditReplayLog,
    CapabilityPolicy,
    ContentAddressedArtifactCache,
    DiskArtifactCache,
    PooledArtifactRunner,
    build_synthetic_importing_wasm,
    check_capability_policy,
    inspect_core_wasm_imports,
    inspect_wit_imports,
)

_EMPTY_CORE_WASM = b"\x00asm\x01\x00\x00\x00"


def test_inspect_and_reject_zero_ambient_wasm_imports() -> None:
    assert inspect_core_wasm_imports(_EMPTY_CORE_WASM) == []
    ok = check_capability_policy(_EMPTY_CORE_WASM)
    assert ok["allowed"] is True
    assert ok["violations"] == []

    bad_bin = build_synthetic_importing_wasm("wasi:http/outgoing-handler@0.2.0", "handle")
    assert inspect_core_wasm_imports(bad_bin) == [("wasi:http/outgoing-handler@0.2.0", "handle")]
    denied = check_capability_policy(bad_bin)
    assert denied["allowed"] is False
    assert any("unauthorized_import:" in v for v in denied["violations"])


def test_allowlist_and_size_limit_and_wit_scan() -> None:
    bad_bin = build_synthetic_importing_wasm("env", "clock_now")
    pol = CapabilityPolicy(allowed_imports=frozenset({"env:*"}), require_zero_ambient=False)
    assert check_capability_policy(bad_bin, pol)["allowed"] is True

    tiny = CapabilityPolicy(max_component_bytes=4)
    assert "size_exceeded" in check_capability_policy(_EMPTY_CORE_WASM, tiny)["violations"][0]

    wit = """
    // comment ignored
    import wasi:filesystem/types@0.2.0;
    export run: func(x: s32) -> s32;
    """
    assert inspect_wit_imports(wit) == ["wasi:filesystem/types@0.2.0"]
    wit_denied = check_capability_policy(_EMPTY_CORE_WASM, wit_text=wit)
    assert wit_denied["allowed"] is False
    assert any("unauthorized_wit_import:" in v for v in wit_denied["violations"])


def test_component_model_binary_and_invalid_bytes() -> None:
    comp = b"\x00asm\x0d\x00\x01\x00meta wasi:sockets/tcp@0.2.0 end"
    assert inspect_core_wasm_imports(comp) == [("wasi:sockets/tcp@0.2.0", "*")]
    assert check_capability_policy(comp)["allowed"] is False
    assert check_capability_policy(b"nope")["allowed"] is False


def test_memory_and_disk_cache_monotonic_proof_scope(tmp_path: Path) -> None:
    mem = ContentAddressedArtifactCache()
    common = {
        "spec_sha": "s1",
        "wit_abi": "scalar_i32",
        "wasm_sha": "w1",
        "host_policy_sha": "p1",
    }
    first = mem.put(**common, proof_scope="cegar_blackbox", component_b64="YQ==")
    assert first.proof_scope == "cegar_blackbox"
    kept = mem.put(**common, proof_scope="sampled_pass", component_b64="Yg==")
    assert kept.proof_scope == "cegar_blackbox"
    assert kept.component_b64 == "YQ=="
    assert mem.get(**common, required_proof_scope="formal_proven") is None
    assert mem.get(**common, required_proof_scope="sampled_pass") is not None

    upgraded = mem.put(
        **common,
        proof_scope="formal_proven",
        component_b64="Yw==",
        cert_bundle={"status": "proven"},
    )
    assert upgraded.proof_scope == "formal_proven"
    assert mem.get(**common, required_proof_scope="formal_proven") is not None

    db_path = tmp_path / "artifacts.sqlite"
    with DiskArtifactCache(db_path) as cache:
        cache.put(**common, proof_scope="cegar_blackbox", component_b64="YQ==")
        downgraded = cache.put(**common, proof_scope="unverified", component_b64="bad")
        assert downgraded.proof_scope == "cegar_blackbox"
        assert cache.count() == 1

    with DiskArtifactCache(db_path) as reopened:
        assert reopened.get(**common, required_proof_scope="formal_proven") is None
        hit = reopened.get(**common, required_proof_scope="cegar_blackbox")
        assert hit is not None and hit.component_b64 == "YQ=="
        reopened.put(
            **common,
            proof_scope="formal_proven",
            component_b64="Yw==",
            cert_bundle={"ok": True},
        )
        assert reopened.get(**common, required_proof_scope="formal_proven") is not None


def test_cache_rejects_unknown_proof_scope(tmp_path: Path) -> None:
    mem = ContentAddressedArtifactCache()
    with pytest.raises(ValueError, match="unknown_proof_scope"):
        mem.put(
            spec_sha="s",
            wit_abi="a",
            wasm_sha="w",
            host_policy_sha="p",
            proof_scope="guesswork",
            component_b64="",
        )
    with (
        DiskArtifactCache(tmp_path / "bad.sqlite") as cache,
        pytest.raises(ValueError, match="unknown_proof_scope"),
    ):
        cache.get(
            spec_sha="s",
            wit_abi="a",
            wasm_sha="w",
            host_policy_sha="p",
            required_proof_scope="guesswork",
        )


def test_pooled_runner_enforces_firewall_before_native_load() -> None:
    runner = PooledArtifactRunner()
    bad_bin = build_synthetic_importing_wasm("wasi:cli/environment@0.2.0", "get-environment")
    with pytest.raises(PermissionError, match="capability_firewall_rejected"):
        runner.load_window("bad_win", bad_bin)
    with pytest.raises(PermissionError, match="capability_firewall_rejected"):
        runner.load_scalar("bad_sca", bad_bin)


def test_audit_replay_log_hash_chain_and_tamper(tmp_path: Path) -> None:
    db = tmp_path / "audit.sqlite"
    jl = tmp_path / "audit.jsonl"
    with AuditReplayLog(db, jl) as log:
        e1 = log.append(
            event_kind="k1",
            spec_sha256="s1",
            wasm_sha256="w1",
            proof_scope="formal_proven",
            policy_sha256="p1",
            inputs_sha256="i1",
            outputs_sha256="o1",
            timestamp_ms=100,
        )
        e2 = log.append(
            event_kind="k2",
            spec_sha256="s2",
            wasm_sha256="w2",
            proof_scope="formal_proven",
            policy_sha256="p2",
            inputs_sha256="i2",
            outputs_sha256="o2",
            timestamp_ms=200,
        )
        assert e2.prev_hash == e1.entry_hash
        assert log.verify_chain() == (True, None)
        assert log.count() == 2
        assert jl.is_file()
        log._conn.execute("UPDATE audit_log SET spec_sha256='bad' WHERE seq=1")
        log._conn.commit()
        assert log.verify_chain() == (False, 1)
