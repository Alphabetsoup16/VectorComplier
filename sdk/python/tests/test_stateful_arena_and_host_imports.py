"""Tests for extended stateful Arena Micro-IR and capability-scoped host imports."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import unittest
from typing import Any

from vectorcompiler.arena_micro_ir import (
    EXTENDED_ARENA_MEM_BYTES,
    IN2_BASE,
    SCRATCH_BASE,
    ArenaMicroIRSpec,
    ArenaPass,
    eval_arena_micro_ir_exact,
    find_arena_smt_witness,
    lower_arena_micro_ir_module,
    parse_python_arena_ir,
    run_arena_micro_ir_wasm,
    validate_arena_micro_ir,
)
from vectorcompiler.client import ManifoldClient
from vectorcompiler.native_accel import AccelBackend
from vectorcompiler.verified_arena import (
    DSSE_VERIFIED_COMPONENT_PAYLOAD_TYPE,
    DSSE_VERIFIED_HOSTED_MODULE_PAYLOAD_TYPE,
    PROOF_SCOPE_EXAMPLE_CHECKED,
    VerifiedArenaCache,
    VerifiedArenaStage,
    execute_and_attest_arena,
    execute_and_attest_arena_dag,
    execute_and_attest_hosted_module,
    export_verified_component,
    inspect_wasm_imports,
    validate_import_allowlist,
    verify_component_receipt,
    verify_hosted_module_receipt,
)


def _stub_sign(payload_type: str, payload: bytes, key_hex: str) -> str:
    mac = hmac.new(
        key_hex.encode("utf-8"),
        payload_type.encode("utf-8") + b":" + payload,
        hashlib.sha256,
    ).hexdigest()
    env = {
        "payloadType": payload_type,
        "payload": base64.b64encode(payload).decode("ascii"),
        "signatures": [{"keyid": "stub", "sig": mac}],
    }
    return json.dumps(env, sort_keys=True, separators=(",", ":"))


def _stub_verify(env_json: str, key_hex: str, expected_type: str) -> bytes:
    env = json.loads(env_json)
    if env.get("payloadType") != expected_type:
        raise ValueError("payload_type_mismatch")
    payload = base64.b64decode(env["payload"])
    want_mac = hmac.new(
        key_hex.encode("utf-8"), expected_type.encode("utf-8") + b":" + payload, hashlib.sha256
    ).hexdigest()
    sigs = env.get("signatures") or []
    if not sigs or not hmac.compare_digest(str(sigs[0].get("sig", "")), want_mac):
        raise ValueError("signature_mismatch")
    return payload


def _popcnt_ir_module() -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "imports": [
            {
                "module": "std.bits",
                "name": "popcnt",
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


def _pure_add_ir_module() -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "helpers": [],
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }


class StatefulArenaTests(unittest.TestCase):
    def test_backwards_compatible_params(self) -> None:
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
        mod = lower_arena_micro_ir_module(spec)
        self.assertEqual(mod["func"]["sig"]["params"], ["i32", "i32", "i32"])

        spec_s0 = ArenaMicroIRSpec(
            elem_type="f32",
            output_mode="scalar",
            ret_type="f32",
            n_scalars=1,
            out_elem_type="f32",
            record_types=(),
            early_returns=(),
            vars=(),
            passes=(ArenaPass(start=0, end_offset=0, body=()),),
            return_expr="s0",
        )
        mod_s0 = lower_arena_micro_ir_module(spec_s0)
        self.assertEqual(mod_s0["func"]["sig"]["params"], ["i32", "i32", "i32", "f32"])

    def test_validation_rejects_invalid_extended_features(self) -> None:
        no_b = ArenaMicroIRSpec(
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
        ok, err = validate_arena_micro_ir(no_b)
        self.assertFalse(ok)
        self.assertEqual(err, "m_without_second_input")

        no_scratch = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="scalar",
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
                    body=({"op": "buf_set", "index": 0, "expr": 1},),
                ),
            ),
            return_expr=0,
        )
        ok, err = validate_arena_micro_ir(no_scratch)
        self.assertFalse(ok)
        self.assertEqual(err, "buf_set_without_scratch")

        deep = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="scalar",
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
                            "op": "for_inner",
                            "var": "j",
                            "start": 0,
                            "end": 2,
                            "body": [
                                {
                                    "op": "while_inner",
                                    "cond": 0,
                                    "body": [],
                                }
                            ],
                        },
                    ),
                ),
            ),
            return_expr=0,
        )
        ok, err = validate_arena_micro_ir(deep)
        self.assertFalse(ok)
        self.assertEqual(err, "loop_nesting_too_deep")

    def test_multi_input_scratch_nested_loops_oob_and_five_band_isolation(self) -> None:
        self.assertEqual(IN2_BASE, 8256)
        self.assertEqual(SCRATCH_BASE, 12288)
        self.assertEqual(EXTENDED_ARENA_MEM_BYTES, 16448)

        # For each i in 0..n, accumulate sum over j in 0..m of a[i] * b[j] into buf[i],
        # also exercise OOB buf_set (-1 and 16) and OOB at_b (m + 5 and -1).
        spec = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="slice",
            ret_type="i32",
            n_scalars=0,
            out_elem_type="i32",
            record_types=(),
            early_returns=(),
            vars=(("row_sum", "i32", 0), ("total", "i32", 0), ("k", "i32", 0)),
            passes=(
                ArenaPass(
                    start=0,
                    end_offset=0,
                    body=(
                        {"op": "set", "var": "row_sum", "expr": 0},
                        {
                            "op": "for_inner",
                            "var": "j",
                            "start": 0,
                            "end": "m",
                            "body": [
                                {
                                    "op": "set",
                                    "var": "row_sum",
                                    "expr": ["add", "row_sum", ["mul", "a[i]", ["at_b", "j"]]],
                                }
                            ],
                        },
                        # Deliberate OOB reads on b (must return 0).
                        {"op": "set", "var": "row_sum", "expr": ["add", "row_sum", ["at_b", -1]]},
                        {
                            "op": "set",
                            "var": "row_sum",
                            "expr": ["add", "row_sum", ["at_b", ["add", "m", 3]]],
                        },
                        # Valid scratch write + deliberate OOB scratch writes (must be no-ops).
                        {"op": "buf_set", "index": "i", "expr": "row_sum"},
                        {"op": "buf_set", "index": -1, "expr": 99999},
                        {"op": "buf_set", "index": 16, "expr": 99999},
                    ),
                ),
                ArenaPass(
                    start=0,
                    end_offset=0,
                    bound_expr="n",
                    body=(
                        {
                            "op": "while_inner",
                            "cond": ["lt", "k", 1],
                            "body": [
                                {"op": "set", "var": "k", "expr": ["add", "k", 1]},
                            ],
                        },
                        {"op": "emit", "expr": ["add", ["buf_get", "i"], ["buf_get", 99]]},
                        {"op": "set", "var": "total", "expr": ["add", "total", ["buf_get", "i"]]},
                    ),
                ),
            ),
            return_expr=0,
            has_second_input=True,
            b_elem_type="i32",
            scratch_len=16,
            scratch_elem_type="i32",
        )
        ok, err = validate_arena_micro_ir(spec)
        self.assertTrue(ok, err)
        mod = lower_arena_micro_ir_module(spec)
        self.assertEqual(mod["func"]["sig"]["params"], ["i32", "i32", "i32", "i32", "i32", "i32"])

        a_vals = [2, 3, -1, 4]
        b_vals = [10, 20, 5]
        want_ret, want_bytes, want_dec = eval_arena_micro_ir_exact(spec, a_vals, 0, b=b_vals)
        self.assertEqual(want_dec, [70, 105, -35, 140])

        with ManifoldClient() as mc:
            res = run_arena_micro_ir_wasm(mc, mod, spec, a_vals, 0, b=b_vals, prefer_native=False)
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["isolation_ok"], "5-band 0xA5 canary isolation failed")
            self.assertEqual(res["ret"], want_ret)
            self.assertEqual(res["out_bytes"], want_bytes)

            # Also verify execute_and_attest_arena passes b= and encodes abi_signature.
            cache = VerifiedArenaCache()
            att = execute_and_attest_arena(
                mc,
                spec,
                [{"arr": a_vals, "s0": 0, "b": b_vals, "want_kind": "slice", "want": want_dec}],
                signing_key_hex="test-key",
                verifying_key_hex="test-key",
                spec_label="outer product row sums",
                cache=cache,
                prefer_native=False,
                signer=_stub_sign,
                verifier=_stub_verify,
            )
            self.assertTrue(att["ok"], att)
            self.assertTrue(att["all_isolation_ok"])
            entries = cache.to_dict()["entries"]
            self.assertEqual(len(entries), 1)
            only_entry = next(iter(entries.values()))
            self.assertIn("b=1:i32", only_entry["abi_signature"])
            self.assertIn("s=16:i32", only_entry["abi_signature"])

    def test_for_inner_continue_break_and_early_return_parity(self) -> None:
        # Inner loop skips j==1 (continue), breaks when j==3 (break), and
        # returns immediately when a[i] + j == 12 (must skip post & second pass!).
        spec = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="scalar",
            ret_type="i32",
            n_scalars=0,
            out_elem_type="i32",
            record_types=(),
            early_returns=(),
            vars=(("acc", "i32", 0), ("hit", "i32", 0)),
            passes=(
                ArenaPass(
                    start=0,
                    end_offset=0,
                    body=(
                        {
                            "op": "for_inner",
                            "var": "j",
                            "start": 0,
                            "end": 5,
                            "body": [
                                {
                                    "op": "if",
                                    "cond": ["eq", "j", 1],
                                    "then": [{"op": "continue"}],
                                    "else": [],
                                },
                                {
                                    "op": "if",
                                    "cond": ["eq", ["add", "a[i]", "j"], 12],
                                    "then": [{"op": "ret", "expr": ["add", 1000, "i"]}],
                                    "else": [],
                                },
                                {
                                    "op": "if",
                                    "cond": ["eq", "j", 3],
                                    "then": [{"op": "break"}],
                                    "else": [],
                                },
                                {
                                    "op": "set",
                                    "var": "acc",
                                    "expr": ["add", "acc", ["add", "a[i]", "j"]],
                                },
                            ],
                        },
                    ),
                    post=({"op": "set", "var": "acc", "expr": ["add", "acc", 100]},),
                ),
                ArenaPass(
                    start=0,
                    end_offset=0,
                    body=({"op": "set", "var": "hit", "expr": ["add", "hit", 1]},),
                ),
            ),
            return_expr=["add", "acc", "hit"],
        )
        ok, err = validate_arena_micro_ir(spec)
        self.assertTrue(ok, err)
        mod = lower_arena_micro_ir_module(spec)

        with ManifoldClient() as mc:
            for arr in ([1, 2], [5, 10, 3], [12]):
                want_ret, _, _ = eval_arena_micro_ir_exact(spec, arr, 0)
                res = run_arena_micro_ir_wasm(mc, mod, spec, arr, 0, prefer_native=False)
                self.assertTrue(res["ok"], res)
                self.assertTrue(res["isolation_ok"])
                self.assertEqual(res["ret"], want_ret, f"mismatch for arr={arr}")

        # Verify early return value specifically: for [5, 10, 3], at i=1, j=2: 10+2==12 -> 1001.
        self.assertEqual(eval_arena_micro_ir_exact(spec, [5, 10, 3], 0)[0], 1001)
        # For [1, 2]: each i adds j=0 and j=2 -> (1+3)+(2+4)=10, post +100, second pass +2 -> 112.
        self.assertEqual(eval_arena_micro_ir_exact(spec, [1, 2], 0)[0], 112)

    def test_while_inner_continue_break_and_early_return_parity(self) -> None:
        spec = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="scalar",
            ret_type="i32",
            n_scalars=0,
            out_elem_type="i32",
            record_types=(),
            early_returns=(),
            vars=(("acc", "i32", 0), ("j", "i32", 0)),
            passes=(
                ArenaPass(
                    start=0,
                    end_offset=0,
                    body=(
                        {"op": "set", "var": "j", "expr": 0},
                        {
                            "op": "while_inner",
                            "cond": ["lt", "j", 6],
                            "body": [
                                {"op": "set", "var": "j", "expr": ["add", "j", 1]},
                                {
                                    "op": "if",
                                    "cond": ["eq", "j", 2],
                                    "then": [{"op": "continue"}],
                                    "else": [],
                                },
                                {
                                    "op": "if",
                                    "cond": ["eq", ["add", "a[i]", "j"], 15],
                                    "then": [{"op": "ret", "expr": ["add", 500, "j"]}],
                                    "else": [],
                                },
                                {
                                    "op": "if",
                                    "cond": ["eq", "j", 5],
                                    "then": [{"op": "break"}],
                                    "else": [],
                                },
                                {"op": "set", "var": "acc", "expr": ["add", "acc", "j"]},
                            ],
                        },
                    ),
                    post=({"op": "set", "var": "acc", "expr": ["add", "acc", 50]},),
                ),
            ),
            return_expr="acc",
        )
        ok, err = validate_arena_micro_ir(spec)
        self.assertTrue(ok, err)
        mod = lower_arena_micro_ir_module(spec)
        with ManifoldClient() as mc:
            for arr in ([1, 2], [11], [12]):
                want_ret, _, _ = eval_arena_micro_ir_exact(spec, arr, 0)
                res = run_arena_micro_ir_wasm(mc, mod, spec, arr, 0, prefer_native=False)
                self.assertTrue(res["ok"], res)
                self.assertTrue(res["isolation_ok"])
                self.assertEqual(res["ret"], want_ret, f"mismatch for arr={arr}")
        self.assertEqual(eval_arena_micro_ir_exact(spec, [11], 0)[0], 504)
        self.assertEqual(eval_arena_micro_ir_exact(spec, [12], 0)[0], 503)

    def test_arena_dag_passes_second_input(self) -> None:
        dot_spec = ArenaMicroIRSpec(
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
                    body=(
                        {
                            "op": "set",
                            "var": "acc",
                            "expr": ["add", "acc", ["mul", "a[i]", ["at_b", "i"]]],
                        },
                    ),
                ),
            ),
            return_expr="acc",
            has_second_input=True,
            b_elem_type="i32",
        )
        with ManifoldClient() as mc:
            res = execute_and_attest_arena_dag(
                [VerifiedArenaStage(name="dot", spec=dot_spec)],
                mc,
                [
                    {
                        "arr": [1, 2, 3],
                        "b": [4, 5, 6],
                        "s0": 0,
                        "want_kind": "scalar",
                        "want": 32,
                    }
                ],
                signing_key_hex="dag-key",
                verifying_key_hex="dag-key",
                dag_label="dot product stage",
                prefer_native=False,
                signer=_stub_sign,
                verifier=_stub_verify,
            )
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["all_isolation_ok"])


class ArenaParserHardeningTests(unittest.TestCase):
    def _count_returns(self, body: list[dict[str, Any]]) -> int:
        total = 0
        for ins in body:
            if ins.get("op") == "return":
                total += 1
            for key in ("body", "then_body", "else_body"):
                sub = ins.get(key)
                if isinstance(sub, list):
                    total += self._count_returns(sub)
        return total

    def _run_parity(
        self,
        spec: ArenaMicroIRSpec,
        cases: list[tuple[list[int | float], int | float, list[int | float] | None]],
    ) -> None:
        ok, err = validate_arena_micro_ir(spec)
        self.assertTrue(ok, err)
        mod = lower_arena_micro_ir_module(spec)
        # Rust vc-ir requires `return` only as the final function instruction.
        self.assertEqual(mod["func"]["body"][-1], {"op": "return"})
        self.assertEqual(self._count_returns(mod["func"]["body"]), 1)
        with ManifoldClient() as mc:
            for arr, s0, b in cases:
                want_ret, want_bytes, _ = eval_arena_micro_ir_exact(spec, arr, s0, b=b)
                res = run_arena_micro_ir_wasm(mc, mod, spec, arr, s0, b=b, prefer_native=False)
                self.assertTrue(res["ok"], res)
                self.assertTrue(res["isolation_ok"], f"isolation failed for arr={arr}, s0={s0}")
                self.assertEqual(res["ret"], want_ret, f"ret mismatch for arr={arr}, s0={s0}")
                self.assertEqual(
                    res["out_bytes"], want_bytes, f"bytes mismatch for arr={arr}, s0={s0}"
                )

    def test_pre_loop_buf_write_and_to_dict(self) -> None:
        src = (
            "def kernel(a, n):\n"
            "    if n <= 0:\n"
            "        return 0\n"
            "    buf = [0] * 16\n"
            "    buf[0] = a[0]\n"
            "    acc = buf[0]\n"
            "    for i in range(1, n):\n"
            "        buf[i] = buf[i - 1] + a[i]\n"
            "        acc += buf[i]\n"
            "    return acc\n"
        )
        spec, err = parse_python_arena_ir(src, "i32", "scalar")
        self.assertIsNotNone(spec, err)
        assert spec is not None
        self.assertTrue(spec.pre_stmts)
        self.assertIn("pre_stmts", spec.to_dict())
        self.assertEqual(eval_arena_micro_ir_exact(spec, [1, 2, 3])[0], 10)
        self.assertEqual(eval_arena_micro_ir_exact(spec, [])[0], 0)
        self._run_parity(spec, [([], 0, None), ([5], 0, None), ([1, 2, 3, 4], 0, None)])

    def test_if_guarded_for_and_while_loops(self) -> None:
        for_src = (
            "def kernel(a, n, s0):\n"
            "    acc = 0\n"
            "    if s0 > 0:\n"
            "        for i in range(n):\n"
            "            acc += a[i]\n"
            "    else:\n"
            "        acc = -7\n"
            "    return acc\n"
        )
        spec_for, err_for = parse_python_arena_ir(for_src, "i32", "scalar")
        self.assertIsNotNone(spec_for, err_for)
        assert spec_for is not None
        self.assertEqual(eval_arena_micro_ir_exact(spec_for, [2, 3, 4], 1)[0], 9)
        self.assertEqual(eval_arena_micro_ir_exact(spec_for, [2, 3, 4], 0)[0], -7)
        self._run_parity(spec_for, [([2, 3, 4], 1, None), ([2, 3, 4], 0, None), ([], 1, None)])

        while_src = (
            "def kernel(a, n, s0):\n"
            "    k = 0\n"
            "    acc = 0\n"
            "    if s0 > 0:\n"
            "        while k < n:\n"
            "            acc += a[k]\n"
            "            k += 1\n"
            "    return acc\n"
        )
        spec_w, err_w = parse_python_arena_ir(while_src, "i32", "scalar")
        self.assertIsNotNone(spec_w, err_w)
        assert spec_w is not None
        self._run_parity(spec_w, [([3, 4, 5], 1, None), ([3, 4, 5], 0, None)])

    def test_buf_param_collision_explicit_and_implicit(self) -> None:
        explicit_src = (
            "def kernel(a, n, buf):\n"
            "    buf = [0] * 8\n"
            "    total = 0\n"
            "    for i in range(n):\n"
            "        buf[i] = a[i] * 2\n"
            "        total += buf[i]\n"
            "    return total\n"
        )
        spec_exp, err_exp = parse_python_arena_ir(explicit_src, "i32", "scalar")
        self.assertIsNotNone(spec_exp, err_exp)
        assert spec_exp is not None
        self.assertEqual(spec_exp.n_scalars, 0)
        self.assertEqual(spec_exp.scratch_len, 8)
        self._run_parity(spec_exp, [([1, 2, 3], 0, None)])

        implicit_src = (
            "def kernel(a, n, buf):\n"
            "    for i in range(n):\n"
            "        buf[i] = a[i] + 1\n"
            "    acc = 0\n"
            "    for x in buf[:n]:\n"
            "        acc += x\n"
            "    return acc\n"
        )
        spec_imp, err_imp = parse_python_arena_ir(implicit_src, "i32", "scalar")
        self.assertIsNotNone(spec_imp, err_imp)
        assert spec_imp is not None
        self.assertEqual(spec_imp.n_scalars, 0)
        self.assertEqual(spec_imp.scratch_len, 64)
        self._run_parity(spec_imp, [([10, 20, 30], 0, None)])

    def test_ann_assign_chained_assign_and_mixed_tuple_swap(self) -> None:
        src = (
            "def kernel(a, n):\n"
            "    buf = [0] * 8\n"
            "    x: int = 0\n"
            "    y = z = 0\n"
            "    buf[0] = 10\n"
            "    buf[1] = 20\n"
            "    for i in range(n):\n"
            "        buf[0], buf[1] = buf[1], buf[0]\n"
            "        x, buf[2] = buf[0], x + a[i]\n"
            "        y = z = x + buf[2]\n"
            "    return y + z\n"
        )
        spec, err = parse_python_arena_ir(src, "i32", "scalar")
        self.assertIsNotNone(spec, err)
        assert spec is not None
        # i=0: swap -> (20,10); x,buf[2] = 20, 0+3 -> (20,3); y=z=23
        # i=1: swap -> (10,20); x,buf[2] = 10, 20+5 -> (10,25); y=z=35 -> return 70
        self.assertEqual(eval_arena_micro_ir_exact(spec, [3, 5])[0], 70)
        self._run_parity(spec, [([], 0, None), ([3], 0, None), ([3, 5], 0, None)])

    def test_bounded_sequence_loops_and_slice_diagnostic(self) -> None:
        outer_src = (
            "def kernel(a, n, b, m):\n"
            "    buf = [0] * 16\n"
            "    k = 0\n"
            "    for x in a:\n"
            "        buf[k] = x\n"
            "        k += 1\n"
            "    s = 0\n"
            "    for y in b:\n"
            "        s += y\n"
            "    for z in buf[:k]:\n"
            "        s += z\n"
            "    return s\n"
        )
        spec, err = parse_python_arena_ir(outer_src, "i32", "scalar")
        self.assertIsNotNone(spec, err)
        assert spec is not None
        self.assertEqual(eval_arena_micro_ir_exact(spec, [1, 2, 3], 0, b=[10, 20])[0], 36)
        self._run_parity(spec, [([1, 2, 3], 0, [10, 20]), ([], 0, [5])])

        inner_src = (
            "def kernel(a, n):\n"
            "    buf = [0] * 16\n"
            "    total = 0\n"
            "    for i in range(n):\n"
            "        buf[i] = a[i]\n"
            "        for v in buf[:i]:\n"
            "            total += v\n"
            "    return total\n"
        )
        spec_in, err_in = parse_python_arena_ir(inner_src, "i32", "scalar")
        self.assertIsNotNone(spec_in, err_in)
        assert spec_in is not None
        # i=0: buf=[1], +0; i=1: buf=[1,2], +1; i=2: buf=[1,2,3], +1+2=3 -> total=4
        self.assertEqual(eval_arena_micro_ir_exact(spec_in, [1, 2, 3])[0], 4)
        self._run_parity(spec_in, [([1, 2, 3], 0, None), ([4], 0, None)])

        slice_src = "def kernel(a, n):\n    x = a[0:2]\n    return x\n"
        spec_sl, err_sl = parse_python_arena_ir(slice_src, "i32", "scalar")
        self.assertIsNone(spec_sl)
        self.assertEqual(err_sl, "py_slice_unsupported_use_range_loop")

        # SMT witness finder must fall back safely on dynamic bound_expr loops.
        spec_dyn, err_dyn = parse_python_arena_ir(
            "def kernel(a, n, s0):\n"
            "    acc = 0\n"
            "    for x in a[:s0]:\n"
            "        acc += x\n"
            "    return acc\n",
            "i32",
            "scalar",
        )
        self.assertIsNotNone(spec_dyn, err_dyn)
        assert spec_dyn is not None
        self._run_parity(spec_dyn, [([10, 20, 30], 10, None), ([], 3, None), ([10, 20], 1, None)])
        wit = find_arena_smt_witness(spec_dyn, spec_dyn, max_len=3)
        self.assertEqual(wit["method"], "differential_fallback")

    def test_ret_in_pre_stmts_and_post_without_mid_func_return(self) -> None:
        # Both validator and Wasmtime must accept ret inside pre_stmts and p.post
        # and match exact evaluator output (skipping remaining passes).
        spec = ArenaMicroIRSpec(
            elem_type="i32",
            output_mode="scalar",
            ret_type="i32",
            n_scalars=1,
            out_elem_type="i32",
            record_types=(),
            early_returns=(),
            vars=(("acc", "i32", 0), ("flag", "i32", 0)),
            passes=(
                ArenaPass(
                    start=0,
                    end_offset=0,
                    body=({"op": "set", "var": "acc", "expr": ["add", "acc", "a[i]"]},),
                    post=(
                        {
                            "op": "if",
                            "cond": ["gt", "acc", 10],
                            "then": [
                                {
                                    "op": "if",
                                    "cond": ["eq", "s0", 2],
                                    "then": [{"op": "ret", "expr": 777}],
                                    "else": [{"op": "ret", "expr": ["add", "acc", 100]}],
                                }
                            ],
                            "else": [],
                        },
                    ),
                ),
                ArenaPass(
                    start=0,
                    end_offset=0,
                    body=({"op": "set", "var": "flag", "expr": 999},),
                ),
            ),
            return_expr=["add", "acc", "flag"],
            pre_stmts=(
                {
                    "op": "if",
                    "cond": ["lt", "s0", 0],
                    "then": [{"op": "ret", "expr": -42}],
                    "else": [],
                },
            ),
        )
        self.assertEqual(eval_arena_micro_ir_exact(spec, [1, 2], -1)[0], -42)
        self.assertEqual(eval_arena_micro_ir_exact(spec, [6, 6], 2)[0], 777)
        self.assertEqual(eval_arena_micro_ir_exact(spec, [6, 6], 0)[0], 112)
        self.assertEqual(eval_arena_micro_ir_exact(spec, [1, 2], 0)[0], 1002)
        self._run_parity(
            spec,
            [([1, 2], -1, None), ([6, 6], 2, None), ([6, 6], 0, None), ([1, 2], 0, None)],
        )

        # Also test parsed ret after pre-loop buf write.
        parsed_pre_ret = (
            "def kernel(a, n):\n"
            "    if n <= 0:\n"
            "        return 0\n"
            "    buf = [0] * 8\n"
            "    buf[0] = a[0]\n"
            "    if buf[0] < 0:\n"
            "        return -99\n"
            "    acc = 0\n"
            "    for i in range(n):\n"
            "        acc += a[i]\n"
            "    return acc\n"
        )
        spec_pr, err_pr = parse_python_arena_ir(parsed_pre_ret, "i32", "scalar")
        self.assertIsNotNone(spec_pr, err_pr)
        assert spec_pr is not None
        self.assertEqual(eval_arena_micro_ir_exact(spec_pr, [-5, 10])[0], -99)
        self.assertEqual(eval_arena_micro_ir_exact(spec_pr, [5, 10])[0], 15)
        self._run_parity(spec_pr, [([], 0, None), ([-5, 10], 0, None), ([5, 10], 0, None)])

    def test_unary_pow_multiarg_minmax_bool_and_diagnostics(self) -> None:
        src = (
            "def kernel(a, n):\n"
            "    acc = 0\n"
            "    for i in range(n):\n"
            "        v = +a[i]\n"
            "        inv = ~v\n"
            "        sq = v ** 2\n"
            "        cu = v ** 3\n"
            "        lo = min(v, sq, cu)\n"
            "        hi = max(v, sq, cu)\n"
            "        nz = bool(v)\n"
            "        acc += (hi - lo) + nz + (inv & 1)\n"
            "    return acc\n"
        )
        spec, err = parse_python_arena_ir(src, "i32", "scalar")
        self.assertIsNotNone(spec, err)
        assert spec is not None
        self._run_parity(spec, [([0, 2, -3], 0, None)])

        f32_inv, err_inv = parse_python_arena_ir(
            "def kernel(a, n):\n"
            "    x = 0.0\n"
            "    for i in range(n):\n"
            "        x = ~a[i]\n"
            "    return x\n",
            "f32",
            "scalar",
        )
        self.assertIsNone(f32_inv)
        self.assertEqual(err_inv, "bad_invert_f32")

        pow4, err_pow4 = parse_python_arena_ir(
            "def kernel(a, n):\n"
            "    x = 0\n"
            "    for i in range(n):\n"
            "        x = a[i] ** 4\n"
            "    return x\n",
            "i32",
            "scalar",
        )
        self.assertIsNone(pow4)
        self.assertEqual(err_pow4, "bad_binop:Pow_unsupported")

        mat, err_mat = parse_python_arena_ir(
            "def kernel(a, n):\n"
            "    x = 0\n"
            "    for i in range(n):\n"
            "        x = a[i] @ 2\n"
            "    return x\n",
            "i32",
            "scalar",
        )
        self.assertIsNone(mat)
        self.assertEqual(err_mat, "bad_binop:MatMult_unsupported")

        cmp_in, err_cmp = parse_python_arena_ir(
            "def kernel(a, n):\n"
            "    x = 0\n"
            "    for i in range(n):\n"
            "        if a[i] in a:\n"
            "            x += 1\n"
            "    return x\n",
            "i32",
            "scalar",
        )
        self.assertIsNone(cmp_in)
        self.assertEqual(err_cmp, "bad_cmp:In_use_explicit_loop")

        call_bad, err_call = parse_python_arena_ir(
            "def kernel(a, n):\n    return sorted(a)\n",
            "i32",
            "scalar",
        )
        self.assertIsNone(call_bad)
        self.assertEqual(err_call, "unsupported_call:sorted_use_loops_and_buf")

        meth_bad, err_meth = parse_python_arena_ir(
            "def kernel(a, n):\n    a.sort()\n    return 0\n",
            "i32",
            "scalar",
        )
        self.assertIsNone(meth_bad)
        self.assertEqual(err_meth, "unsupported_method:sort_use_buf_or_out_append")


class ScopedHostImportTests(unittest.TestCase):
    def test_validate_import_allowlist_fail_closed(self) -> None:
        self.assertEqual(validate_import_allowlist([], require_zero_ambient=True), (True, []))
        ok, errs = validate_import_allowlist(["std.bits:popcnt"], require_zero_ambient=True)
        self.assertFalse(ok)
        self.assertEqual(errs, ["unauthorized_import:std.bits:popcnt"])

        ok, errs = validate_import_allowlist(
            ["std.bits:popcnt"],
            allowed_imports=["*"],
            require_zero_ambient=False,
        )
        self.assertFalse(ok)
        self.assertEqual(errs, ["wildcard_allowlist_disallowed"])

        ok, errs = validate_import_allowlist(
            ["std.bits:popcnt"],
            allowed_imports=["std.bits:*"],
            require_zero_ambient=False,
        )
        self.assertFalse(ok)
        self.assertEqual(errs, ["wildcard_allowlist_disallowed"])

        ok, errs = validate_import_allowlist(
            ["std.bits:popcnt"],
            allowed_imports=None,
            require_zero_ambient=False,
        )
        self.assertFalse(ok)
        self.assertEqual(errs, ["missing_import_allowlist"])

        ok, errs = validate_import_allowlist(
            ["std.bits:popcnt"],
            allowed_imports=["std.bits:popcnt"],
            require_zero_ambient=False,
        )
        self.assertTrue(ok)
        self.assertEqual(errs, [])

    def test_inspect_wasm_imports_real_and_malformed(self) -> None:
        with ManifoldClient() as mc:
            accel = AccelBackend(client=mc)
            wasm_pure = accel.compile_wasm(_pure_add_ir_module())
            self.assertEqual(inspect_wasm_imports(wasm_pure), [])

            wasm_popcnt = accel.compile_wasm(_popcnt_ir_module())
            self.assertEqual(inspect_wasm_imports(wasm_popcnt), ["std.bits:popcnt"])

        with self.assertRaisesRegex(ValueError, "invalid_wasm_magic"):
            inspect_wasm_imports(b"not-wasm")
        with self.assertRaisesRegex(ValueError, "truncated_wasm_section"):
            inspect_wasm_imports(b"\x00asm\x01\x00\x00\x00\x02\x10\x01")

    def test_duplicate_wasm_import_section_rejected(self) -> None:
        # Import entry: module="std.bits", name="popcnt", kind=0x00 (func), type_idx=0
        mod_bytes = b"std.bits"
        name_bytes = b"popcnt"
        imp_payload = (
            bytes([1, len(mod_bytes)])
            + mod_bytes
            + bytes([len(name_bytes)])
            + name_bytes
            + bytes([0x00, 0x00])
        )
        sec2 = bytes([2, len(imp_payload)]) + imp_payload
        dup_wasm = b"\x00asm\x01\x00\x00\x00" + sec2 + sec2
        with self.assertRaisesRegex(ValueError, "duplicate_wasm_import_section"):
            inspect_wasm_imports(dup_wasm)

    def test_execute_and_attest_hosted_module_popcnt(self) -> None:
        ir = _popcnt_ir_module()
        with ManifoldClient() as mc:
            res = execute_and_attest_hosted_module(
                mc,
                ir,
                [
                    {"args": [0], "expect_i32": 0},
                    {"args": [0b101101], "expect_i32": 4},
                    {"args": [-1], "expect_i32": 32},
                ],
                allowed_imports=["std.bits:popcnt"],
                signing_key_hex="host-key",
                verifying_key_hex="host-key",
                link_builtin=True,
                signer=_stub_sign,
                verifier=_stub_verify,
            )
            self.assertTrue(res["ok"], res)
            self.assertFalse(res["zero_ambient_imports"])
            self.assertEqual(res["declared_host_imports"], ["std.bits:popcnt"])
            self.assertEqual(res["wasm_imports"], ["std.bits:popcnt"])
            self.assertEqual(
                res["envelope"]["payloadType"], DSSE_VERIFIED_HOSTED_MODULE_PAYLOAD_TYPE
            )
            self.assertTrue(res["verification"]["ok"])

            env = res["envelope"]
            # require_zero_ambient=True must reject an importing receipt.
            v_zero = verify_hosted_module_receipt(
                env, "host-key", require_zero_ambient=True, verifier=_stub_verify
            )
            self.assertFalse(v_zero["ok"])
            self.assertEqual(v_zero["error"], "ambient_imports_not_excluded")

            # Mismatched allowlist must reject receipt declaring std.bits:popcnt.
            v_mismatch = verify_hosted_module_receipt(
                env,
                "host-key",
                allowed_imports=["std.math:abs"],
                verifier=_stub_verify,
            )
            self.assertFalse(v_mismatch["ok"])
            self.assertEqual(v_mismatch["error"], "unauthorized_import:std.bits:popcnt")

            # Wildcard allowlists must fail closed.
            for bad_allow in (["*"], ["std.bits:*"]):
                v_wc = verify_hosted_module_receipt(
                    env,
                    "host-key",
                    allowed_imports=bad_allow,
                    verifier=_stub_verify,
                )
                self.assertFalse(v_wc["ok"])
                self.assertEqual(v_wc["error"], "wildcard_allowlist_disallowed")

            # Failing case must refuse to sign.
            r_fail = execute_and_attest_hosted_module(
                mc,
                ir,
                [{"args": [0b111], "expect_i32": 99}],
                allowed_imports=["std.bits:popcnt"],
                signing_key_hex="host-key",
                verifying_key_hex="host-key",
                link_builtin=True,
                signer=_stub_sign,
                verifier=_stub_verify,
            )
            self.assertFalse(r_fail["ok"])
            self.assertIsNone(r_fail["envelope"])

        # Undeclared import must fail closed BEFORE execution.
        class _NoRunClient:
            def run(self, **_kwargs: Any) -> dict[str, Any]:
                raise AssertionError("mc.run must not be called for unauthorized imports")

        with self.assertRaisesRegex(ValueError, "unauthorized_import:std.bits:popcnt"):
            execute_and_attest_hosted_module(
                _NoRunClient(),
                ir,
                [{"args": [1], "expect_i32": 1}],
                allowed_imports=["std.math:abs"],
                signing_key_hex="host-key",
                signer=_stub_sign,
                verifier=_stub_verify,
            )

        with self.assertRaisesRegex(ValueError, "wildcard_allowlist_disallowed"):
            execute_and_attest_hosted_module(
                _NoRunClient(),
                ir,
                [{"args": [1], "expect_i32": 1}],
                allowed_imports=["*"],
                signing_key_hex="host-key",
                signer=_stub_sign,
                verifier=_stub_verify,
            )

    def test_export_verified_component_honest_imports_and_allowlist(self) -> None:
        fake_comp = b"\x00asm\x0d\x00\x01\x00fake-component"
        fake_sha = hashlib.sha256(fake_comp).hexdigest()

        class _FakeCompClient:
            def emit_component(self, **_kwargs: Any) -> dict[str, Any]:
                return {
                    "ok": True,
                    "component_b64": base64.b64encode(fake_comp).decode("ascii"),
                    "sha256": fake_sha,
                    "component_verified": True,
                    "wit": (
                        "package vectorcompiler:test@0.5.0;\n"
                        "world w { export run: func(x: s32) -> s32; }\n"
                    ),
                }

        ir_imp = _popcnt_ir_module()
        # Reject when require_zero_ambient=True even if allowed_imports includes it.
        r_reject = export_verified_component(
            _FakeCompClient(),
            ir_module=ir_imp,
            signing_key_hex="comp-key",
            verifying_key_hex="comp-key",
            require_zero_ambient=True,
            allowed_imports=["std.bits:popcnt"],
            signer=_stub_sign,
            verifier=_stub_verify,
        )
        self.assertFalse(r_reject["ok"])
        self.assertIsNone(r_reject["envelope"])
        self.assertEqual(r_reject["error"], "unauthorized_import:std.bits:popcnt")

        # Succeed with honest zeroAmbientImports=False when explicitly allowlisted.
        r_ok = export_verified_component(
            _FakeCompClient(),
            ir_module=ir_imp,
            signing_key_hex="comp-key",
            verifying_key_hex="comp-key",
            require_zero_ambient=False,
            allowed_imports=["std.bits:popcnt"],
            proof_scope=PROOF_SCOPE_EXAMPLE_CHECKED,
            signer=_stub_sign,
            verifier=_stub_verify,
        )
        self.assertTrue(r_ok["ok"], r_ok)
        self.assertFalse(r_ok["zero_ambient_imports"])
        self.assertEqual(r_ok["declared_host_imports"], ["std.bits:popcnt"])
        self.assertEqual(r_ok["envelope"]["payloadType"], DSSE_VERIFIED_COMPONENT_PAYLOAD_TYPE)

        # verify_component_receipt must reject require_zero_ambient=True and wrong allowlist.
        self.assertFalse(
            verify_component_receipt(
                r_ok["envelope"],
                "comp-key",
                require_zero_ambient=True,
                verifier=_stub_verify,
            )["ok"]
        )
        self.assertFalse(
            verify_component_receipt(
                r_ok["envelope"],
                "comp-key",
                require_zero_ambient=False,
                allowed_imports=["std.math:abs"],
                verifier=_stub_verify,
            )["ok"]
        )
        self.assertFalse(
            verify_component_receipt(
                r_ok["envelope"],
                "comp-key",
                require_zero_ambient=False,
                allowed_imports=["std.bits:*"],
                verifier=_stub_verify,
            )["ok"]
        )
        self.assertTrue(
            verify_component_receipt(
                r_ok["envelope"],
                "comp-key",
                require_zero_ambient=False,
                allowed_imports=["std.bits:popcnt"],
                verifier=_stub_verify,
            )["ok"]
        )


if __name__ == "__main__":
    unittest.main()
