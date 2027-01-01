"""Tests for standalone deterministic Arena verification, caching, and Ed25519 receipts."""

from __future__ import annotations

import base64
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from vectorcompiler.arena_micro_ir import (
    ArenaMicroIRSpec,
    ArenaPass,
    validate_arena_micro_ir,
)
from vectorcompiler.client import ManifoldClient
from vectorcompiler.native_accel import _try_import_native, has_native_ed25519
from vectorcompiler.verified_arena import (
    DSSE_VERIFIED_ARENA_PAYLOAD_TYPE,
    PROOF_SCOPE_EXAMPLE_CHECKED,
    PROOF_SCOPE_FORMAL_PROVEN,
    PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED,
    CachedArenaArtifact,
    VerifiedArenaCache,
    execute_and_attest_arena,
    proof_scope_satisfies,
    verify_arena_receipt,
)


def _sum_i32_spec() -> ArenaMicroIRSpec:
    spec = ArenaMicroIRSpec(
        elem_type="i32",
        output_mode="scalar",
        ret_type="i32",
        n_scalars=0,
        out_elem_type="i32",
        record_types=(),
        early_returns=(),
        vars=(("acc", "i32", 0),),
        passes=(
            ArenaPass(
                start=0,
                end_offset=0,
                body=({"op": "set", "var": "acc", "expr": ["add", "acc", "a[i]"]},),
            ),
        ),
        return_expr="acc",
    )
    ok, err = validate_arena_micro_ir(spec)
    assert ok, err
    return spec


class VerifiedArenaTests(unittest.TestCase):
    def test_proof_scope_monotonicity(self) -> None:
        self.assertTrue(
            proof_scope_satisfies(PROOF_SCOPE_FORMAL_PROVEN, PROOF_SCOPE_EXAMPLE_CHECKED)
        )
        self.assertTrue(
            proof_scope_satisfies(
                PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED,
                PROOF_SCOPE_EXAMPLE_CHECKED,
            )
        )
        self.assertFalse(
            proof_scope_satisfies(
                PROOF_SCOPE_EXAMPLE_CHECKED,
                PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED,
            )
        )
        self.assertFalse(
            proof_scope_satisfies(PROOF_SCOPE_EXAMPLE_CHECKED, PROOF_SCOPE_FORMAL_PROVEN)
        )
        self.assertFalse(proof_scope_satisfies("invalid", PROOF_SCOPE_EXAMPLE_CHECKED))

    def test_cache_integrity_and_scope_downgrade_rejection(self) -> None:
        wasm = b"\x00asm\x01\x00\x00\x00"
        wasm_sha = hashlib.sha256(wasm).hexdigest()
        cache = VerifiedArenaCache()
        key = cache.make_cache_key(
            "sum  i32  values",
            abi_signature="arena:i32:scalar:0",
            host_policy="pure_arena_no_imports",
            proof_scope=PROOF_SCOPE_EXAMPLE_CHECKED,
        )
        key_norm = cache.make_cache_key(
            "sum i32 values",
            abi_signature="arena:i32:scalar:0",
            host_policy="pure_arena_no_imports",
            proof_scope=PROOF_SCOPE_EXAMPLE_CHECKED,
        )
        self.assertEqual(key, key_norm)

        entry = CachedArenaArtifact(
            cache_key=key,
            spec_sha256=hashlib.sha256(b"sum i32 values").hexdigest(),
            abi_signature="arena:i32:scalar:0",
            host_policy="pure_arena_no_imports",
            proof_scope=PROOF_SCOPE_EXAMPLE_CHECKED,
            ir_sha256="a" * 64,
            wasm_sha256=wasm_sha,
            wasm_hex=wasm.hex(),
        )
        cache.put(entry)
        self.assertIsNotNone(cache.get(key, min_proof_scope=PROOF_SCOPE_EXAMPLE_CHECKED))
        self.assertIsNone(cache.get(key, min_proof_scope=PROOF_SCOPE_FORMAL_PROVEN))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cache.json"
            cache.save(p)
            reloaded = VerifiedArenaCache.load(p)
            self.assertEqual(
                reloaded.to_dict()["integrity_sha256"],
                cache.to_dict()["integrity_sha256"],
            )
            tampered = json.loads(p.read_text(encoding="utf-8"))
            tampered["entries"][key]["proof_scope"] = PROOF_SCOPE_FORMAL_PROVEN
            p.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cache_integrity_mismatch"):
                VerifiedArenaCache.load(p)

    def test_verify_arena_receipt_rejects_wrong_payload_type(self) -> None:
        env = {"payloadType": "application/vnd.other+json", "payload": "", "signatures": []}
        verdict = verify_arena_receipt(env, "00" * 32, verifier=lambda a, b, c: b"{}")
        self.assertFalse(verdict["ok"])
        self.assertEqual(verdict["error"], "payload_type_mismatch")

    def test_execute_and_attest_arena_native_ed25519(self) -> None:
        if not has_native_ed25519():
            self.skipTest("native _vc_py Ed25519 bindings not installed")
        mod = _try_import_native()
        assert mod is not None
        sk_hex, pk_hex = mod.generate_ed25519_keypair()
        spec = _sum_i32_spec()
        cache = VerifiedArenaCache()
        res = execute_and_attest_arena(
            ManifoldClient(),
            spec,
            [
                {"arr": [1, 2, 3, 4], "s0": 0, "want_kind": "scalar", "want": 10},
                {"arr": [-5, 10, 0], "s0": 0, "want_kind": "scalar", "want": 5},
            ],
            signing_key_hex=sk_hex,
            verifying_key_hex=pk_hex,
            properties=[
                (
                    "pair_equals_single",
                    lambda run_fn: bool(run_fn([2, 3], 0)["ret"] == run_fn([5], 0)["ret"]),
                )
            ],
            spec_label="sum i32 values",
            cache=cache,
        )
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["all_isolation_ok"])
        self.assertEqual(res["proof_scope"], PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED)
        self.assertEqual(res["envelope"]["payloadType"], DSSE_VERIFIED_ARENA_PAYLOAD_TYPE)
        self.assertTrue(res["verification"]["ok"])

        bad = dict(res["envelope"])
        decoded = json.loads(base64.b64decode(bad["payload"]))
        decoded["allIsolationOk"] = False
        bad["payload"] = base64.b64encode(json.dumps(decoded).encode("utf-8")).decode("ascii")
        self.assertFalse(verify_arena_receipt(bad, pk_hex)["ok"])
        self.assertFalse(
            verify_arena_receipt(
                res["envelope"], pk_hex, min_proof_scope=PROOF_SCOPE_FORMAL_PROVEN
            )["ok"]
        )


if __name__ == "__main__":
    unittest.main()
