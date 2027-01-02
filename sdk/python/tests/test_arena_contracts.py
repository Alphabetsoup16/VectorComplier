"""Tests for declarative Arena contracts, Z3/fallback verification, and proof scopes."""

from __future__ import annotations

import base64
import hashlib
import json
import unittest
from typing import Any

from vectorcompiler import (
    PROOF_SCOPE_INFERRED_CONTRACT_PROVEN,
    ArenaContract,
    parse_inferred_contract_json,
    validate_contract_for_output_mode,
    verify_arena_contract_z3,
)
from vectorcompiler.arena_micro_ir import (
    ArenaGuard,
    ArenaMicroIRSpec,
    ArenaPass,
    eval_arena_micro_ir_exact,
    parse_python_arena_ir,
    validate_arena_micro_ir,
)
from vectorcompiler.client import ManifoldClient
from vectorcompiler.verified_arena import (
    PROOF_SCOPE_EXAMPLE_CHECKED,
    PROOF_SCOPE_FORMAL_PROVEN,
    PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED,
    PROOF_SCOPE_STRENGTH,
    VerifiedArenaCache,
    execute_and_attest_arena,
    proof_scope_satisfies,
)


def _insertion_sort_spec(*, descending: bool = False) -> ArenaMicroIRSpec:
    cmp_op = "lt" if descending else "gt"
    spec = ArenaMicroIRSpec(
        elem_type="i32",
        output_mode="slice",
        ret_type="i32",
        n_scalars=0,
        out_elem_type="i32",
        record_types=(),
        early_returns=(),
        vars=(("lim", "i32", ["min", "n", 64]), ("key", "i32", 0), ("j", "i32", 0)),
        passes=(
            ArenaPass(
                start=0,
                end_offset=0,
                bound_expr="lim",
                body=({"op": "buf_set", "index": "i", "expr": "a[i]"},),
            ),
            ArenaPass(
                start=1,
                end_offset=0,
                bound_expr="lim",
                body=(
                    {"op": "set", "var": "key", "expr": ["buf_get", "i"]},
                    {"op": "set", "var": "j", "expr": ["sub", "i", 1]},
                    {
                        "op": "while_inner",
                        "cond": ["land", ["ge", "j", 0], [cmp_op, ["buf_get", "j"], "key"]],
                        "max_steps": 64,
                        "body": [
                            {"op": "buf_set", "index": ["add", "j", 1], "expr": ["buf_get", "j"]},
                            {"op": "set", "var": "j", "expr": ["sub", "j", 1]},
                        ],
                    },
                    {"op": "buf_set", "index": ["add", "j", 1], "expr": "key"},
                ),
            ),
            ArenaPass(
                start=0,
                end_offset=0,
                bound_expr="lim",
                body=({"op": "emit", "expr": ["buf_get", "i"]},),
            ),
        ),
        return_expr="lim",
        scratch_len=64,
        scratch_elem_type="i32",
    )
    ok, err = validate_arena_micro_ir(spec)
    assert ok, err
    return spec


def _prefix_max_spec(*, buggy: bool = False) -> ArenaMicroIRSpec:
    cmp_op = "lt" if buggy else "gt"
    spec = ArenaMicroIRSpec(
        elem_type="i32",
        output_mode="slice",
        ret_type="i32",
        n_scalars=0,
        out_elem_type="i32",
        record_types=(),
        early_returns=(),
        vars=(("cur", "i32", 0),),
        passes=(
            ArenaPass(
                start=0,
                end_offset=0,
                body=(
                    {
                        "op": "if",
                        "cond": ["lor", ["eq", "i", 0], [cmp_op, "a[i]", "cur"]],
                        "then": [{"op": "set", "var": "cur", "expr": "a[i]"}],
                        "else": [],
                    },
                    {"op": "emit", "expr": "cur"},
                ),
            ),
        ),
        return_expr="n",
    )
    ok, err = validate_arena_micro_ir(spec)
    assert ok, err
    return spec


def _dot_product_spec(*, buggy: bool = False) -> ArenaMicroIRSpec:
    arith = "add" if buggy else "mul"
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
                bound_expr=["min", "n", "m"],
                body=(
                    {
                        "op": "set",
                        "var": "acc",
                        "expr": ["add", "acc", [arith, "a[i]", ["at_b", "i"]]],
                    },
                ),
            ),
        ),
        return_expr="acc",
        has_second_input=True,
        b_elem_type="i32",
    )
    ok, err = validate_arena_micro_ir(spec)
    assert ok, err
    return spec


def _upper_median_spec(*, buggy: bool = False) -> ArenaMicroIRSpec:
    rank_expr: Any = ["div", ["sub", "lim", 1], 2] if buggy else ["div", "lim", 2]
    spec = ArenaMicroIRSpec(
        elem_type="i32",
        output_mode="result_i32",
        ret_type="i32",
        n_scalars=0,
        out_elem_type="i32",
        record_types=(),
        early_returns=(ArenaGuard(cond=["eq", "n", 0], ret_expr=["err", -1]),),
        vars=(("lim", "i32", ["min", "n", 64]), ("key", "i32", 0), ("j", "i32", 0)),
        passes=(
            ArenaPass(
                start=0,
                end_offset=0,
                bound_expr="lim",
                body=({"op": "buf_set", "index": "i", "expr": "a[i]"},),
            ),
            ArenaPass(
                start=1,
                end_offset=0,
                bound_expr="lim",
                body=(
                    {"op": "set", "var": "key", "expr": ["buf_get", "i"]},
                    {"op": "set", "var": "j", "expr": ["sub", "i", 1]},
                    {
                        "op": "while_inner",
                        "cond": ["land", ["ge", "j", 0], ["gt", ["buf_get", "j"], "key"]],
                        "max_steps": 64,
                        "body": [
                            {"op": "buf_set", "index": ["add", "j", 1], "expr": ["buf_get", "j"]},
                            {"op": "set", "var": "j", "expr": ["sub", "j", 1]},
                        ],
                    },
                    {"op": "buf_set", "index": ["add", "j", 1], "expr": "key"},
                ),
            ),
        ),
        return_expr=["ok", ["buf_get", rank_expr]],
        scratch_len=64,
        scratch_elem_type="i32",
    )
    ok, err = validate_arena_micro_ir(spec)
    assert ok, err
    return spec


def _fake_sign_verify() -> tuple[Any, Any]:
    """Deterministic stub DSSEv1 signer/verifier for unit tests without native wheel."""

    def _sign(payload_type: str, payload: bytes, key_hex: str) -> str:
        sig = hashlib.sha256(key_hex.encode("utf-8") + b":" + payload).hexdigest()
        return json.dumps(
            {
                "payloadType": payload_type,
                "payload": base64.b64encode(payload).decode("ascii"),
                "signatures": [{"keyid": "stub", "sig": sig}],
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    def _verify(env_json: str, _pub_hex: str, expected_type: str) -> bytes:
        env = json.loads(env_json)
        if env.get("payloadType") != expected_type:
            raise ValueError("type_mismatch")
        return base64.b64decode(env["payload"])

    return _sign, _verify


class ArenaContractsTests(unittest.TestCase):
    def test_contract_validation_and_serialization(self) -> None:
        c = ArenaContract(
            preconditions=("a_non_decreasing",),
            clauses=({"kind": "non_decreasing"}, {"kind": "same_multiset_a", "cap": 64}),
            description="Sort ascending.",
        )
        roundtrip = ArenaContract.from_dict(c.to_dict())
        self.assertEqual(roundtrip.sha256(), c.sha256())

        with self.assertRaisesRegex(ValueError, "contract_requires_at_least_one_clause"):
            ArenaContract(clauses=())
        with self.assertRaisesRegex(ValueError, "unknown_precondition"):
            ArenaContract(preconditions=("bad_pre",), clauses=({"kind": "non_decreasing"},))
        with self.assertRaisesRegex(ValueError, "unknown_clause_kind"):
            ArenaContract(clauses=({"kind": "nope"},))
        with self.assertRaisesRegex(ValueError, "clause_not_json_safe"):
            ArenaContract(clauses=({"kind": "elem_bounds", "lo": float("nan")},))

    def test_validate_contract_for_output_mode(self) -> None:
        sort_c = ArenaContract(clauses=({"kind": "non_decreasing"},))
        self.assertEqual(
            validate_contract_for_output_mode(sort_c, "slice", has_second_input=False),
            (True, "ok"),
        )
        ok, err = validate_contract_for_output_mode(sort_c, "scalar", has_second_input=False)
        self.assertFalse(ok)
        self.assertIn("clause_mode_mismatch", err)

        dot_c = ArenaContract(clauses=({"kind": "dot_product_ab"},))
        ok_b, err_b = validate_contract_for_output_mode(dot_c, "scalar", has_second_input=False)
        self.assertFalse(ok_b)
        self.assertEqual(err_b, "clause_requires_second_input:dot_product_ab")

        pre_b = ArenaContract(
            preconditions=("b_non_decreasing",),
            clauses=({"kind": "non_decreasing"},),
        )
        ok_p, err_p = validate_contract_for_output_mode(pre_b, "slice", has_second_input=False)
        self.assertFalse(ok_p)
        self.assertEqual(err_p, "precondition_requires_second_input:b_non_decreasing")

    def test_parse_inferred_contract_json_fail_closed(self) -> None:
        c, err = parse_inferred_contract_json("")
        self.assertIsNone(c)
        self.assertEqual(err, "empty_contract")

        c, err = parse_inferred_contract_json("ABSTAIN: unsupported I/O")
        self.assertIsNone(c)
        self.assertEqual(err, "model_abstained")

        c, err = parse_inferred_contract_json("not json at all")
        self.assertIsNone(c)
        self.assertEqual(err, "no_json_object")

        c, err = parse_inferred_contract_json('{"preconditions": [], "clauses": []}')
        self.assertIsNone(c)
        self.assertIn("invalid_contract", err)

        fenced = '```json\n{"preconditions": [], "clauses": [{"kind": "non_decreasing"}]}\n```'
        c_ok, err_ok = parse_inferred_contract_json(fenced)
        self.assertIsNotNone(c_ok)
        self.assertEqual(err_ok, "ok")

    def test_gold_pass_and_mutation_catch_across_core_kernels(self) -> None:
        cases = [
            (
                "sort",
                _insertion_sort_spec(descending=False),
                _insertion_sort_spec(descending=True),
                ArenaContract(
                    clauses=({"kind": "non_decreasing"}, {"kind": "same_multiset_a", "cap": 64})
                ),
            ),
            (
                "prefix_max",
                _prefix_max_spec(buggy=False),
                _prefix_max_spec(buggy=True),
                ArenaContract(clauses=({"kind": "prefix_max_a", "cap": 64},)),
            ),
            (
                "dot_product",
                _dot_product_spec(buggy=False),
                _dot_product_spec(buggy=True),
                ArenaContract(clauses=({"kind": "dot_product_ab"},)),
            ),
            (
                "upper_median",
                _upper_median_spec(buggy=False),
                _upper_median_spec(buggy=True),
                ArenaContract(
                    clauses=(
                        {"kind": "result_err_iff_empty", "err_code": -1},
                        {"kind": "upper_median_a", "cap": 64, "err_code": -1},
                    )
                ),
            ),
        ]
        for label, gold_spec, bad_spec, contract in cases:
            v_ok = verify_arena_contract_z3(gold_spec, contract, max_len=3)
            self.assertIn(v_ok["status"], ("unsat_bounded", "concrete_passed"), (label, v_ok))
            self.assertEqual(v_ok["max_len"], 3, (label, v_ok))
            self.assertEqual(v_ok["preconditions"], list(contract.preconditions), (label, v_ok))
            if v_ok["status"] == "unsat_bounded":
                self.assertEqual(v_ok["method"], "z3_bv32", (label, v_ok))
                self.assertEqual(
                    v_ok["checked_representation"], "arena_micro_ir_bv32", (label, v_ok)
                )
                self.assertIsNone(v_ok["fallback_reason"], (label, v_ok))
            else:
                self.assertEqual(v_ok["method"], "concrete_25", (label, v_ok))
                self.assertEqual(
                    v_ok["checked_representation"], "arena_micro_ir_concrete_25", (label, v_ok)
                )
                self.assertIsNotNone(v_ok["fallback_reason"], (label, v_ok))

            v_bad = verify_arena_contract_z3(bad_spec, contract, max_len=3)
            self.assertEqual(v_bad["status"], "sat", (label, v_bad))
            self.assertIn("violated_clause", v_bad)
            self.assertEqual(v_bad["max_len"], 3, (label, v_bad))
            self.assertEqual(v_bad["preconditions"], list(contract.preconditions), (label, v_bad))
            if v_bad["method"] == "z3_bv32":
                self.assertEqual(
                    v_bad["checked_representation"], "arena_micro_ir_bv32", (label, v_bad)
                )
                self.assertIsNone(v_bad["fallback_reason"], (label, v_bad))
            elif v_bad["method"] == "concrete_probe_screen":
                self.assertEqual(
                    v_bad["checked_representation"], "arena_micro_ir_concrete_25", (label, v_bad)
                )
                self.assertIsNone(v_bad["fallback_reason"], (label, v_bad))
            else:
                self.assertEqual(
                    v_bad["checked_representation"], "arena_micro_ir_concrete_25", (label, v_bad)
                )
                self.assertIsNotNone(v_bad["fallback_reason"], (label, v_bad))

    def test_concrete_f32_fallback_metadata(self) -> None:
        f32_spec = ArenaMicroIRSpec(
            elem_type="f32",
            output_mode="scalar",
            ret_type="f32",
            n_scalars=0,
            out_elem_type="f32",
            record_types=(),
            early_returns=(),
            vars=(),
            passes=(ArenaPass(start=0, end_offset=0, body=()),),
            return_expr=0.0,
        )
        ok, err = validate_arena_micro_ir(f32_spec)
        self.assertTrue(ok, err)
        contract = ArenaContract(
            preconditions=("s0_non_negative",),
            clauses=({"kind": "non_negative"},),
        )
        verdict = verify_arena_contract_z3(f32_spec, contract, max_len=3)
        self.assertEqual(verdict["status"], "concrete_passed")
        self.assertEqual(verdict["method"], "concrete_25")
        self.assertEqual(verdict["max_len"], 3)
        self.assertEqual(verdict["preconditions"], ["s0_non_negative"])
        self.assertEqual(verdict["checked_representation"], "arena_micro_ir_concrete_25")
        self.assertEqual(verdict["fallback_reason"], "f32_or_concrete_only")

    def test_local_m_variable_without_second_input_and_undefined_m_rejected(self) -> None:
        code = (
            "def f(a, n):\n"
            "    m = n\n"
            "    if m == 0:\n"
            "        return 0\n"
            "    acc = 0\n"
            "    for i in range(m):\n"
            "        acc += a[i]\n"
            "    return acc\n"
        )
        spec, err = parse_python_arena_ir(code, "i32", "scalar")
        self.assertIsNotNone(spec, err)
        assert spec is not None
        self.assertFalse(spec.has_second_input)
        ok, verr = validate_arena_micro_ir(spec)
        self.assertTrue(ok, verr)
        self.assertEqual(eval_arena_micro_ir_exact(spec, [])[0], 0)
        self.assertEqual(eval_arena_micro_ir_exact(spec, [3, 4, 5])[0], 12)

        undef_m = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="scalar",
            ret_type="i32",
            n_scalars=0,
            out_elem_type="i32",
            record_types=(),
            early_returns=(),
            vars=(),
            passes=(ArenaPass(start=0, end_offset=0, body=()),),
            return_expr="m",
        )
        ok_u, err_u = validate_arena_micro_ir(undef_m)
        self.assertFalse(ok_u)
        self.assertEqual(err_u, "m_without_second_input")

    def test_proof_scope_ordering_and_verified_arena_contract_receipt(self) -> None:
        self.assertLess(
            PROOF_SCOPE_STRENGTH[PROOF_SCOPE_EXAMPLE_CHECKED],
            PROOF_SCOPE_STRENGTH[PROOF_SCOPE_INFERRED_CONTRACT_PROVEN],
        )
        self.assertLess(
            PROOF_SCOPE_STRENGTH[PROOF_SCOPE_INFERRED_CONTRACT_PROVEN],
            PROOF_SCOPE_STRENGTH[PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED],
        )
        self.assertLess(
            PROOF_SCOPE_STRENGTH[PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED],
            PROOF_SCOPE_STRENGTH[PROOF_SCOPE_FORMAL_PROVEN],
        )
        self.assertTrue(
            proof_scope_satisfies(
                PROOF_SCOPE_INFERRED_CONTRACT_PROVEN,
                PROOF_SCOPE_EXAMPLE_CHECKED,
            )
        )
        self.assertFalse(
            proof_scope_satisfies(
                PROOF_SCOPE_INFERRED_CONTRACT_PROVEN,
                PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED,
            )
        )

        contract = ArenaContract(
            clauses=({"kind": "non_decreasing"}, {"kind": "same_multiset_a", "cap": 64})
        )
        good_spec = _insertion_sort_spec(descending=False)
        bad_spec = _insertion_sort_spec(descending=True)
        sign_fn, verify_fn = _fake_sign_verify()
        cache = VerifiedArenaCache()
        cases = [
            {"arr": [], "s0": 0, "want_kind": "slice", "want": []},
            {"arr": [3, 1, 2], "s0": 0, "want_kind": "slice", "want": [1, 2, 3]},
        ]

        with ManifoldClient() as mc:
            # Buggy candidate must be rejected before issuing any receipt.
            r_bad = execute_and_attest_arena(
                mc,
                bad_spec,
                cases,
                contract=contract,
                contract_mode="caller",
                signing_key_hex="00" * 32,
                verifying_key_hex="11" * 32,
                signer=sign_fn,
                verifier=verify_fn,
            )
            self.assertFalse(r_bad["ok"])
            self.assertIsNone(r_bad["envelope"])
            self.assertEqual(r_bad["contract_verdict"]["status"], "sat")

            r_caller = execute_and_attest_arena(
                mc,
                good_spec,
                cases,
                contract=contract,
                contract_mode="caller",
                signing_key_hex="00" * 32,
                verifying_key_hex="11" * 32,
                spec_label="bounded sort caller",
                cache=cache,
                signer=sign_fn,
                verifier=verify_fn,
            )
            self.assertTrue(r_caller["ok"], r_caller)
            self.assertTrue(r_caller["verification"]["ok"])
            v_caller = r_caller["contract_verdict"]
            v_status = v_caller["status"]
            want_caller_scope = (
                PROOF_SCOPE_FORMAL_PROVEN
                if v_status == "unsat_bounded"
                else PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED
            )
            self.assertEqual(r_caller["proof_scope"], want_caller_scope)
            caller_body = r_caller["verification"]["payload"]
            self.assertEqual(caller_body["smtMaxLen"], 3)
            self.assertEqual(caller_body["smtMethod"], v_caller["method"])
            self.assertEqual(caller_body["smtFallbackReason"], v_caller["fallback_reason"])
            self.assertEqual(caller_body["contractPreconditions"], list(contract.preconditions))
            self.assertEqual(
                caller_body["checkedRepresentation"], v_caller["checked_representation"]
            )
            if v_status == "unsat_bounded":
                self.assertEqual(caller_body["smtMethod"], "z3_bv32")
                self.assertIsNone(caller_body["smtFallbackReason"])
                self.assertEqual(caller_body["checkedRepresentation"], "arena_micro_ir_bv32")

            r_inf = execute_and_attest_arena(
                mc,
                good_spec,
                cases,
                contract=contract,
                contract_mode="inferred",
                signing_key_hex="00" * 32,
                verifying_key_hex="11" * 32,
                spec_label="bounded sort inferred",
                cache=cache,
                signer=sign_fn,
                verifier=verify_fn,
            )
            self.assertTrue(r_inf["ok"], r_inf)
            want_inf_scope = (
                PROOF_SCOPE_INFERRED_CONTRACT_PROVEN
                if v_status == "unsat_bounded"
                else PROOF_SCOPE_PROPERTY_AND_EXAMPLE_CHECKED
            )
            self.assertEqual(r_inf["proof_scope"], want_inf_scope)

    def test_probe_screen_and_elem_type_filtering(self) -> None:
        from unittest.mock import patch

        from vectorcompiler import arena_contracts as ac

        bad_sort = _insertion_sort_spec(descending=True)
        good_sort = _insertion_sort_spec(descending=False)
        contract = ArenaContract(
            clauses=({"kind": "non_decreasing"}, {"kind": "same_multiset_a", "cap": 64}),
        )

        # Direct bounded queries default to use_probe_screen=False (exact length-bounded check).
        dot_code = (
            "def kernel(a, n, b, m):\n"
            "    acc = 0\n"
            "    for i in range(min(2, min(n, m))):\n"
            "        acc += a[i] * b[i]\n"
            "    return acc\n"
        )
        dot_spec, dot_err = parse_python_arena_ir(dot_code, "i32", "scalar", has_second_input=True)
        self.assertIsNotNone(dot_spec, dot_err)
        assert dot_spec is not None
        dot_ctr = ArenaContract(clauses=({"kind": "dot_product_ab"},))
        v_dot_direct = verify_arena_contract_z3(dot_spec, dot_ctr, max_len=2)
        if v_dot_direct["method"] == "z3_bv32":
            self.assertEqual(v_dot_direct["status"], "unsat_bounded")
        else:
            self.assertEqual(v_dot_direct["fallback_reason"], "z3_not_installed")
            self.assertEqual(v_dot_direct["status"], "sat")
        v_dot_probe = verify_arena_contract_z3(dot_spec, dot_ctr, max_len=2, use_probe_screen=True)
        self.assertEqual(v_dot_probe["status"], "sat")
        self.assertEqual(v_dot_probe["method"], "concrete_probe_screen")
        self.assertIsNone(v_dot_probe["fallback_reason"])

        # a[i - 1] vs a[i + (-1)] equivalence under range(2, n) and OOB rejections.
        sp_sub, e_sub = parse_python_arena_ir(
            "def kernel(a, n):\n    acc = 0\n    for i in range(2, n):\n        acc += a[i] - a[i - 1]\n    return acc\n",
            "i32",
            "scalar",
            out_elem_type="i32",
        )
        sp_neg, e_neg = parse_python_arena_ir(
            "def kernel(a, n):\n    acc = 0\n    for i in range(2, n):\n        acc += a[i] - a[i + (-1)]\n    return acc\n",
            "i32",
            "scalar",
            out_elem_type="i32",
        )
        self.assertIsNotNone(sp_sub, e_sub)
        self.assertIsNotNone(sp_neg, e_neg)
        assert sp_sub is not None and sp_neg is not None
        for arr in ([], [5], [5, 9], [1, 4, 10], [-3, 7, 2, 15, 0]):
            self.assertEqual(
                eval_arena_micro_ir_exact(sp_sub, arr, 0)[0],
                eval_arena_micro_ir_exact(sp_neg, arr, 0)[0],
            )
        sp_oob0, e_oob0 = parse_python_arena_ir(
            "def kernel(a, n):\n    acc = 0\n    for i in range(0, n):\n        acc += a[i - 1]\n    return acc\n",
            "i32",
            "scalar",
            out_elem_type="i32",
        )
        self.assertIsNone(sp_oob0)
        self.assertIn("a_i_minus_1_oob", e_oob0)
        sp_oob_m, e_oob_m = parse_python_arena_ir(
            "def kernel(a, n, b, m):\n    acc = 0\n    for i in range(2, m):\n        acc += a[i - 1]\n    return acc\n",
            "i32",
            "scalar",
            out_elem_type="i32",
            has_second_input=True,
        )
        self.assertIsNone(sp_oob_m)
        self.assertIn("a_i_minus_1_oob", e_oob_m)

        # Buggy sort is caught cheaply when opting in to the concrete probe screen.
        v_bad = verify_arena_contract_z3(bad_sort, contract, max_len=2, use_probe_screen=True)
        self.assertEqual(v_bad["status"], "sat")
        self.assertEqual(v_bad["method"], "concrete_probe_screen")
        self.assertIsNone(v_bad["fallback_reason"])
        self.assertEqual(v_bad["checked_representation"], "arena_micro_ir_concrete_25")

        # Clean screen continues through Z3 unchanged and deduplicates fallback on error.
        v_good_stock = verify_arena_contract_z3(
            good_sort, contract, max_len=2, use_probe_screen=False
        )
        v_good_probe = verify_arena_contract_z3(
            good_sort, contract, max_len=2, use_probe_screen=True
        )
        self.assertEqual(v_good_stock["status"], v_good_probe["status"])
        self.assertEqual(v_good_stock["method"], v_good_probe["method"])

        orig_concrete = ac._verify_contract_concrete
        calls = {"n": 0}

        def _counted(*args: Any, **kwargs: Any) -> dict[str, Any]:
            calls["n"] += 1
            return orig_concrete(*args, **kwargs)

        with (
            patch.object(ac, "_verify_contract_concrete", side_effect=_counted),
            patch.object(ac, "_sym_eval_arena_micro_ir", return_value=None),
        ):
            v_fb = verify_arena_contract_z3(good_sort, contract, max_len=2, use_probe_screen=True)
        self.assertEqual(v_fb["status"], "concrete_passed")
        self.assertEqual(calls["n"], 1)

        # Element-type filtering rejects mismatched f32/u8 clauses for i32 kernels.
        ok_f32, err_f32 = validate_contract_for_output_mode(
            ArenaContract(clauses=({"kind": "weighted_clamp_sum_f32"},)),
            "scalar",
            has_second_input=True,
            elem_type="i32",
        )
        self.assertFalse(ok_f32)
        self.assertTrue(err_f32.startswith("clause_elem_type_mismatch:weighted_clamp_sum_f32"))

        ok_u8, err_u8 = validate_contract_for_output_mode(
            ArenaContract(clauses=({"kind": "mode_bucket_u8"},)),
            "result_i32",
            has_second_input=False,
            elem_type="i32",
        )
        self.assertFalse(ok_u8)
        self.assertTrue(err_u8.startswith("clause_elem_type_mismatch:mode_bucket_u8"))


if __name__ == "__main__":
    unittest.main()
