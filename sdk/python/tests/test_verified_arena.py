"""Tests for standalone deterministic Arena verification, caching, and Ed25519 receipts."""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

from vectorcompiler.arena_micro_ir import (
    ArenaGuard,
    ArenaMicroIRSpec,
    ArenaPass,
    validate_arena_micro_ir,
)
from vectorcompiler.client import ManifoldClient
from vectorcompiler.native_accel import _try_import_native, has_native_ed25519
from vectorcompiler.verified_arena import (
    DSSE_VERIFIED_ARENA_DAG_PAYLOAD_TYPE,
    DSSE_VERIFIED_ARENA_PAYLOAD_TYPE,
    DSSE_VERIFIED_COMPONENT_PAYLOAD_TYPE,
    PROOF_SCOPE_EXAMPLE_CHECKED,
    PROOF_SCOPE_FORMAL_PROVEN,
    PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED,
    CachedArenaArtifact,
    VerifiedArenaCache,
    VerifiedArenaStage,
    _extract_result_kind_and_value,
    _values_match,
    execute_and_attest_arena,
    execute_and_attest_arena_dag,
    export_verified_component,
    proof_scope_satisfies,
    verify_arena_dag_receipt,
    verify_arena_receipt,
    verify_component_receipt,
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

    def test_structured_output_decoding_and_matching(self) -> None:
        slice_spec = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="slice",
            ret_type="i32",
            n_scalars=0,
            out_elem_type="i32",
            record_types=(),
            early_returns=(),
            vars=(),
            passes=(),
            return_expr=0,
        )
        k, v = _extract_result_kind_and_value(
            {"ret": 2, "out_bytes": struct.pack("<ii", 10, -3)}, slice_spec
        )
        self.assertTrue(_values_match(k, v, "slice", [10, -3]))
        self.assertFalse(_values_match(k, v, "slice", [10, 99]))

        rec_spec = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="record",
            ret_type="i32",
            n_scalars=0,
            out_elem_type="i32",
            record_types=("i32", "f32"),
            early_returns=(),
            vars=(),
            passes=(),
            return_expr=0,
        )
        k, v = _extract_result_kind_and_value(
            {"ret": 2, "out_bytes": struct.pack("<if", 7, 1.5)}, rec_spec
        )
        self.assertTrue(_values_match(k, v, "record", [7, 1.5]))

        res_spec = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="result_i32",
            ret_type="i32",
            n_scalars=0,
            out_elem_type="i32",
            record_types=(),
            early_returns=(),
            vars=(),
            passes=(),
            return_expr=0,
        )
        k, v = _extract_result_kind_and_value(
            {"ret": 0, "out_bytes": struct.pack("<ii", 0, 42)}, res_spec
        )
        self.assertTrue(_values_match(k, v, "result_i32", {"ok": True, "tag": 0, "value": 42}))

    def test_verify_arena_receipt_rejects_partial_pass(self) -> None:
        partial_payload = json.dumps(
            {
                "proofScope": PROOF_SCOPE_EXAMPLE_CHECKED,
                "allIsolationOk": True,
                "casesPassed": 1,
                "casesTotal": 2,
                "propertiesPassed": 0,
                "propertiesTotal": 0,
            }
        ).encode("utf-8")
        env = {"payloadType": DSSE_VERIFIED_ARENA_PAYLOAD_TYPE, "payload": "", "signatures": []}
        verdict = verify_arena_receipt(env, "00" * 32, verifier=lambda a, b, c: partial_payload)
        self.assertFalse(verdict["ok"])
        self.assertEqual(verdict["error"], "cases_not_all_passed")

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

        # Raising property or failing case must fail closed without emitting a receipt.
        def _boom(_run_fn):
            raise RuntimeError("boom")

        r_err = execute_and_attest_arena(
            ManifoldClient(),
            spec,
            [{"arr": [1, 2], "s0": 0, "want_kind": "scalar", "want": 3}],
            signing_key_hex=sk_hex,
            verifying_key_hex=pk_hex,
            properties=[("boom", _boom)],
            spec_label="sum fail",
        )
        self.assertFalse(r_err["ok"])
        self.assertIsNone(r_err["envelope"])
        self.assertEqual(r_err["property_results"][0]["detail"], "exception:RuntimeError")

    def test_execute_and_attest_arena_dag_and_upstream_err(self) -> None:
        if not has_native_ed25519():
            self.skipTest("native _vc_py Ed25519 bindings not installed")
        mod = _try_import_native()
        assert mod is not None
        sk_hex, pk_hex = mod.generate_ed25519_keypair()

        # Stage 1: emit positive elements into slice.
        pos_slice = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="slice",
            ret_type="i32",
            n_scalars=0,
            out_elem_type="i32",
            record_types=(),
            early_returns=(),
            vars=(),
            passes=(
                ArenaPass(
                    start=0,
                    end_offset=0,
                    body=(
                        {
                            "op": "if",
                            "cond": ["gt", "a[i]", 0],
                            "then": [{"op": "emit", "expr": "a[i]"}],
                            "else": [],
                        },
                    ),
                ),
            ),
            return_expr="out_len",
        )
        sum_spec = _sum_i32_spec()
        stages = [
            VerifiedArenaStage(name="positives", spec=pos_slice),
            VerifiedArenaStage(
                name="total",
                spec=sum_spec,
                arr_source="stage:positives",
                s0_source="zero",
            ),
        ]
        res = execute_and_attest_arena_dag(
            stages,
            ManifoldClient(),
            [
                {"arr": [-3, 4, 0, 6], "s0": 0, "want_kind": "scalar", "want": 10},
                {"arr": [-1, -2], "s0": 0, "want_kind": "scalar", "want": 0},
            ],
            signing_key_hex=sk_hex,
            verifying_key_hex=pk_hex,
            dag_label="positive sum pipeline",
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["stage_count"], 2)
        self.assertTrue(res["all_isolation_ok"])
        self.assertEqual(res["envelope"]["payloadType"], DSSE_VERIFIED_ARENA_DAG_PAYLOAD_TYPE)
        self.assertTrue(res["verification"]["ok"])

        # Tamper and scope downgrade must fail closed.
        bad = dict(res["envelope"])
        decoded = json.loads(base64.b64decode(bad["payload"]))
        decoded["allIsolationOk"] = False
        bad["payload"] = base64.b64encode(json.dumps(decoded).encode("utf-8")).decode("ascii")
        self.assertFalse(verify_arena_dag_receipt(bad, pk_hex)["ok"])
        self.assertFalse(
            verify_arena_dag_receipt(
                res["envelope"], pk_hex, min_proof_scope=PROOF_SCOPE_FORMAL_PROVEN
            )["ok"]
        )

        # Upstream result_i32 error must fail closed into the DAG receipt path.
        guard_res = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="result_i32",
            ret_type="i32",
            n_scalars=0,
            out_elem_type="i32",
            record_types=(),
            early_returns=(ArenaGuard(cond=["eq", "n", 0], ret_expr=["err", -1]),),
            vars=(),
            passes=(ArenaPass(start=0, end_offset=0, body=()),),
            return_expr=["ok", "n"],
        )
        scale_spec = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="scalar",
            ret_type="i32",
            n_scalars=1,
            out_elem_type="i32",
            record_types=(),
            early_returns=(),
            vars=(),
            passes=(ArenaPass(start=0, end_offset=0, body=()),),
            return_expr=["mul", "s0", 10],
        )
        err_dag = execute_and_attest_arena_dag(
            [
                VerifiedArenaStage(name="check", spec=guard_res),
                VerifiedArenaStage(
                    name="scale",
                    spec=scale_spec,
                    arr_source="initial",
                    s0_source="stage:check",
                ),
            ],
            ManifoldClient(),
            [
                {"arr": [1, 2, 3], "s0": 0, "want_kind": "scalar", "want": 30},
                {"arr": [], "s0": 0, "want_kind": "scalar", "want": 0},
            ],
            signing_key_hex=sk_hex,
            verifying_key_hex=pk_hex,
            dag_label="checked scale pipeline",
        )
        self.assertFalse(err_dag["ok"])
        self.assertIsNone(err_dag["envelope"])
        self.assertEqual(err_dag["results"][1]["error"], "upstream_err:check")

    def test_export_verified_component_native_ed25519(self) -> None:
        if not has_native_ed25519():
            self.skipTest("native _vc_py Ed25519 bindings not installed")
        mod = _try_import_native()
        assert mod is not None
        sk_hex, pk_hex = mod.generate_ed25519_keypair()

        with ManifoldClient() as mc:
            scalar_mod = mc.decode_compact_tokens(
                ["local_get_0", "local_get_1", "i32_add", "return"],
                mode="typed_wasm",
                param_types=["i32", "i32"],
                result_type="i32",
            )
            res = export_verified_component(
                mc,
                ir_module=scalar_mod,
                package="vectorcompiler:verifiedtest@0.5.0",
                interface="math",
                signing_key_hex=sk_hex,
                verifying_key_hex=pk_hex,
                spec_label="i32 add component",
            )
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["component_verified"])
        self.assertTrue(res["zero_ambient_imports"])
        self.assertEqual(res["component_bytes"][:8], b"\x00asm\x0d\x00\x01\x00")
        self.assertEqual(res["envelope"]["payloadType"], DSSE_VERIFIED_COMPONENT_PAYLOAD_TYPE)
        self.assertTrue(res["verification"]["ok"])

        bad = dict(res["envelope"])
        decoded = json.loads(base64.b64decode(bad["payload"]))
        decoded["zeroAmbientImports"] = False
        bad["payload"] = base64.b64encode(json.dumps(decoded).encode("utf-8")).decode("ascii")
        self.assertFalse(verify_component_receipt(bad, pk_hex)["ok"])
        self.assertFalse(
            verify_component_receipt(
                res["envelope"], pk_hex, min_proof_scope=PROOF_SCOPE_FORMAL_PROVEN
            )["ok"]
        )


if __name__ == "__main__":
    unittest.main()
