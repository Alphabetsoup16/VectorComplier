"""Unit tests for Wave 5 Pillar #6 (`native_accel.py` PyO3 bridge & `ManifoldClient` fallback)."""

from __future__ import annotations

import base64
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from vectorcompiler.client import ManifoldClient
from vectorcompiler.native_accel import (
    AccelBackend,
    _find_vectorc_binary,
    _iter_native_so_candidates,
    _try_import_native,
    has_native_accel,
    has_native_batch_accel,
    has_native_ed25519,
)


class _MockNativeModule:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def mask_step(
        self,
        param_types: list[str],
        result_type: str,
        token_ids: list[int],
        locals_arg: list[str] | None,
        memory_pages: int | None,
        max_tokens: int,
        max_control_depth: int,
        allow_arena: bool,
    ) -> dict[str, Any]:
        self.calls.append(
            (
                "mask_step",
                (
                    param_types,
                    result_type,
                    token_ids,
                    locals_arg,
                    memory_pages,
                    max_tokens,
                    max_control_depth,
                    allow_arena,
                ),
            )
        )
        return {
            "valid_mask": [True, False, True],
            "vocab_size": 3,
            "is_finished": False,
            "steps_taken": len(token_ids),
            "control_depth": 0,
        }

    def compile_wasm(self, ir_json: str) -> bytes:
        self.calls.append(("compile_wasm", json.loads(ir_json)))
        return b"\x00asm\x01\x00\x00\x00native"

    def execute_wasm(
        self,
        wasm_bytes: bytes,
        args: list[int],
        export: str,
        fuel: int,
        max_wall_ms: int | None,
    ) -> int:
        self.calls.append(("execute_wasm", (wasm_bytes, args, export, fuel, max_wall_ms)))
        return sum(args)

    def mask_step_batch(self, requests_json: str) -> str:
        reqs = json.loads(requests_json)
        self.calls.append(("mask_step_batch", len(reqs)))
        return json.dumps(
            [
                {
                    "ok": True,
                    "valid_token_ids": [0, 2],
                    "valid_token_names": ["local_get_0", "i32_add"],
                    "valid_mask": [True, False, True],
                    "vocab_size": 3,
                    "is_finished": False,
                    "steps_taken": len(r.get("token_ids") or r.get("prefix_names") or []),
                    "control_depth": 0,
                    "module": None,
                }
                for r in reqs
            ]
        )

    def eval_cases_batch(self, requests_json: str) -> str:
        reqs = json.loads(requests_json)
        self.calls.append(("eval_cases_batch", len(reqs)))
        return json.dumps(
            [
                {
                    "all_passed": True,
                    "pass_rate": 1.0,
                    "trapped": False,
                    "passed": len(r.get("cases") or []),
                    "total": len(r.get("cases") or []),
                }
                for r in reqs
            ]
        )


class _MockManifoldClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.closed = False

    def mask(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("mask", kwargs))
        return {"mask": [True, True, False], "finished": False, "vocab_size": 3}

    def run(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("run", kwargs))
        return {"ok": True, "result": sum(kwargs.get("args") or [])}

    def close(self) -> None:
        self.closed = True


_ADD_IR: dict[str, Any] = {
    "program_ir_version": 2,
    "export_name": "run",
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


class NativeAccelTest(unittest.TestCase):
    def test_detection_helper(self) -> None:
        with mock.patch("vectorcompiler.native_accel._try_import_native", return_value=None):
            self.assertFalse(has_native_accel())
        self.assertTrue(has_native_accel(native_module=_MockNativeModule()))
        incomplete = types.SimpleNamespace(mask_step=lambda *a: None)
        self.assertFalse(has_native_accel(native_module=incomplete))

    def test_native_pyo3_dispatch_when_module_present(self) -> None:
        native = _MockNativeModule()
        client = _MockManifoldClient()
        backend = AccelBackend(client=client, native_module=native, prefer_native=True)

        self.assertTrue(backend.is_native)
        self.assertEqual(backend.backend_name, "native_pyo3")

        m = backend.mask_step(["i32", "i32"], "i32", [1, 2], locals=["i32"])
        self.assertEqual(m["backend"], "native_pyo3")
        self.assertEqual(m["valid_mask"], [True, False, True])

        wasm = backend.compile_wasm({"program_ir_version": 2, "op": "add"})
        self.assertEqual(wasm, b"\x00asm\x01\x00\x00\x00native")

        # execute_wasm with precompiled bytes
        r1 = backend.execute_wasm(wasm_bytes=wasm, args=[10, 32], fuel=12_345)
        self.assertEqual(r1, {"ok": True, "result": 42, "backend": "native_pyo3"})

        # execute_wasm compiling from ir_module on the fly
        r2 = backend.execute_wasm(ir_module={"program_ir_version": 2}, args=[7, 8])
        self.assertEqual(r2, {"ok": True, "result": 15, "backend": "native_pyo3"})

        # Fallback ManifoldClient was never touched
        self.assertEqual(client.calls, [])

    def test_transparent_fallback_to_manifold_client(self) -> None:
        client = _MockManifoldClient()
        with mock.patch("vectorcompiler.native_accel._try_import_native", return_value=None):
            backend = AccelBackend(client=client, native_module=None, prefer_native=True)

        self.assertFalse(backend.is_native)
        self.assertEqual(backend.backend_name, "manifold_subprocess")

        m = backend.mask_step(["i32"], "i32", [3], locals=["i32"], memory_pages=2)
        self.assertEqual(m["backend"], "manifold_subprocess")
        self.assertEqual(m["valid_mask"], [True, True, False])
        self.assertFalse(m["is_finished"])
        mask_kwargs = client.calls[0][1]
        self.assertEqual(mask_kwargs["mode"], "typed_wasm")
        self.assertEqual(mask_kwargs["prefix_tokens"], [3])
        self.assertEqual(mask_kwargs["max_body_tokens"], 48)
        self.assertEqual(mask_kwargs["num_params"], 1)
        self.assertEqual(mask_kwargs["locals"], ["i32"])
        self.assertEqual(mask_kwargs["memory_pages"], 2)
        self.assertTrue(mask_kwargs["allow_memory"])
        self.assertFalse(mask_kwargs["decode"])
        self.assertNotIn("token_ids", mask_kwargs)
        self.assertNotIn("max_tokens", mask_kwargs)

        with (
            mock.patch("vectorcompiler.native_accel.subprocess.run") as run_mock,
            mock.patch(
                "vectorcompiler.native_accel._find_vectorc_binary", return_value="/mock/vectorc"
            ),
        ):

            def _fake_compile(cmd: list[str], **_kw: Any) -> Any:
                out_idx = cmd.index("--output") + 1
                Path(cmd[out_idx]).write_bytes(b"\x00asm\x01\x00\x00\x00subproc")
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")

            run_mock.side_effect = _fake_compile
            wasm = backend.compile_wasm(_ADD_IR)
        self.assertEqual(wasm, b"\x00asm\x01\x00\x00\x00subproc")

        res = backend.execute_wasm(ir_module=_ADD_IR, args=[5, 6], fuel=20_000, max_wall_ms=17)
        self.assertEqual(res["result"], 11)
        self.assertEqual(res["backend"], "manifold_subprocess")
        self.assertIn("ir", client.calls[1][1])
        self.assertEqual(client.calls[1][1]["wall_ms"], 17)

        # execute_wasm with raw wasm_bytes passes wasm_path instead of dropping bytes
        seen_wasm_exists: list[bool] = []
        orig_run = client.run

        def _capture_run(**kwargs: Any) -> dict[str, Any]:
            wp = kwargs.get("wasm_path")
            seen_wasm_exists.append(bool(wp and Path(wp).is_file()))
            return orig_run(**kwargs)

        client.run = _capture_run  # type: ignore[method-assign]
        res_bytes = backend.execute_wasm(wasm_bytes=wasm, args=[10, 32], fuel=20_000)
        self.assertEqual(res_bytes["result"], 42)
        self.assertEqual(seen_wasm_exists, [True])
        self.assertEqual(client.calls[2][1]["wall_ms"], 5_000)

        self.assertEqual([c[0] for c in client.calls], ["mask", "run", "run"])

        # prefer_native=False forces fallback even when a native module is provided
        forced_fallback = AccelBackend(
            client=client, native_module=_MockNativeModule(), prefer_native=False
        )
        self.assertFalse(forced_fallback.is_native)

        with self.assertRaises(ValueError):
            backend.execute_wasm(args=[1, 2])

    def test_live_fallback_integration_when_binaries_exist(self) -> None:
        try:
            vectorc_bin = _find_vectorc_binary()
        except FileNotFoundError:
            self.skipTest("vectorc binary not built locally")
        manifold_bin = Path(vectorc_bin).with_name("manifold")
        if not manifold_bin.is_file() and not os.environ.get("MANIFOLD_BIN"):
            self.skipTest("manifold binary not built locally")

        with AccelBackend(prefer_native=False) as backend:
            m = backend.mask_step(["i32", "i32"], "i32", [])
            self.assertEqual(m["backend"], "manifold_subprocess")
            self.assertIn("valid_mask", m)
            self.assertIn("is_finished", m)
            self.assertIsInstance(m["valid_mask"], list)
            self.assertGreater(len(m["valid_mask"]), 0)

            wasm = backend.compile_wasm(_ADD_IR)
            self.assertTrue(wasm.startswith(b"\x00asm\x01\x00\x00\x00"))

            res = backend.execute_wasm(wasm_bytes=wasm, args=[20, 22], fuel=50_000)
            self.assertTrue(res.get("ok"))
            self.assertEqual(res.get("result"), 42)
            self.assertEqual(res.get("backend"), "manifold_subprocess")

    def test_legacy_batch_client_gets_single_cases_with_guest_deadlines(self) -> None:
        client = _MockManifoldClient()
        with (
            mock.patch.object(
                client,
                "run",
                return_value={"ok": True, "result_scalar": {"type": "i32", "value": 7}},
            ) as run,
            AccelBackend(client=client, prefer_native=False) as backend,
        ):
            cases = [{"args": [2, 5], "expect": 7}, {"args": [3, 4], "expect": 7}]
            out = backend.eval_cases_batch(
                [
                    {"ir": _ADD_IR, "cases": cases, "max_wall_ms": 17},
                    {"ir": _ADD_IR, "cases": cases, "max_wall_ms": None},
                ]
            )
        self.assertTrue(all(row["all_passed"] for row in out))
        self.assertEqual(
            [call.kwargs.get("wall_ms") for call in run.call_args_list], [17, 17, None, None]
        )
        self.assertFalse(any("cases" in call.kwargs for call in run.call_args_list))

    def test_fallback_limits_large_readbacks_per_batch(self) -> None:
        client = _MockManifoldClient()
        server_info = {"capabilities": {"experimental": {"vectorcompiler/run_case_errors": {}}}}

        def run_batch(**kwargs: Any) -> dict[str, Any]:
            return {
                "batch_results": [
                    {"index": i, "ok": True, "result_scalar": {"type": "i32", "value": 7}}
                    for i in range(len(kwargs["cases"]))
                ]
            }

        with (
            mock.patch.object(client, "server_info", server_info, create=True),
            mock.patch.object(client, "run", side_effect=run_batch) as run,
            AccelBackend(client=client, prefer_native=False) as backend,
        ):
            case = {"args": [2, 5], "expect": 7, "read_memory_len": 65_536}
            request = {"ir": dict(_ADD_IR, memory_pages=1), "cases": [case] * 16}
            out = backend.eval_cases_batch([request])

        self.assertEqual(out[0]["passed"], 16)
        self.assertEqual([len(call.kwargs["cases"]) for call in run.call_args_list], [7, 7, 2])

    def test_live_fallback_batch_reuses_run_for_each_compatible_group(self) -> None:
        try:
            vectorc_bin = _find_vectorc_binary()
        except FileNotFoundError:
            self.skipTest("vectorc binary not built locally")
        manifold_bin = os.environ.get("MANIFOLD_BIN") or str(
            Path(vectorc_bin).with_name("manifold")
        )
        if not Path(manifold_bin).is_file():
            self.skipTest("manifold binary not built locally")

        div = dict(
            _ADD_IR,
            func=dict(
                _ADD_IR["func"],
                body=[
                    *_ADD_IR["func"]["body"][:2],
                    {"op": "i32_div_s"},
                    {"op": "return"},
                ],
            ),
        )
        float_identity = dict(
            _ADD_IR,
            func=dict(
                _ADD_IR["func"],
                sig={"params": ["f64"], "results": ["f64"]},
                body=[{"op": "local_get", "index": 0}, {"op": "return"}],
            ),
        )
        loop = dict(
            _ADD_IR,
            func=dict(
                _ADD_IR["func"],
                sig={"params": ["i32"], "results": ["i32"]},
                body=[
                    {
                        "op": "loop",
                        "body": [{"op": "local_get", "index": 0}, {"op": "br_if", "depth": 0}],
                    },
                    {"op": "i32_const", "value": 7},
                    {"op": "return"},
                ],
            ),
        )
        mem = dict(
            _ADD_IR,
            memory_pages=1,
            func=dict(
                _ADD_IR["func"],
                body=[
                    {"op": "local_get", "index": 0},
                    {"op": "i32_load8_u", "offset": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_store8", "offset": 0},
                    {"op": "return"},
                ],
            ),
        )
        imported = {
            "program_ir_version": 2,
            "export_name": "popcnt",
            "imports": [
                {
                    "module": "std.bits",
                    "name": "popcnt",
                    "sig": {"params": ["i32"], "results": ["i32"]},
                }
            ],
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
        mem_case = {"args": [0, 74], "expect": 0, "expect_memory_hex": "4a", "read_memory_len": 1}
        requests = [
            {
                "ir": div,
                "cases": [
                    {"args": [8, 0], "expect": 0},
                    {"args": [2**31, 1], "expect": -(2**31)},
                    {"args": [12, 3], "expect": {"type": "i32", "value": 4}},
                    {"args": [9, 3], "expect": 4},
                    {"args": [10, 2], "expect": 5},
                ],
            },
            {"ir": mem, "cases": [mem_case, mem_case, dict(mem_case, memory_hex="05", expect=5)]},
            {"ir": imported, "cases": [{"args": [0], "expect": 0}, {"args": [7], "expect": 3}]},
            {
                "ir": loop,
                "cases": [{"args": [1], "expect": 7}, {"args": [0], "expect": 7}],
                "max_wall_ms": 50,
                "fuel": 1_000_000_000,
            },
            {
                "ir": loop,
                "cases": [{"args": [1], "expect": 7}, {"args": [0], "expect": 7}],
                "max_wall_ms": None,
                "fuel": 100,
            },
            {
                "ir": float_identity,
                "cases": [
                    {"args": [{"type": "f64", "value": value}], "expect": 2.0}
                    for value in [float("nan"), 2.0, float("inf"), float("-inf")]
                ],
            },
        ]
        with ManifoldClient(binary=manifold_bin) as client:
            experimental = client.server_info["capabilities"].get("experimental", {})
            if "vectorcompiler/run_case_errors" not in experimental:
                self.skipTest("manifold binary predates per-case error support")

            backend = AccelBackend(client=client, prefer_native=False)
            with mock.patch.object(client, "run", wraps=client.run) as run:
                out = backend.eval_cases_batch(requests)
            self.assertEqual(run.call_count, 7)
            self.assertEqual(
                [c.kwargs.get("wall_ms") for c in run.call_args_list],
                [5_000] * 4 + [50, None, 5_000],
            )
            self.assertEqual(
                sum(len(c.kwargs.get("cases", [None])) for c in run.call_args_list), 18
            )
            self.assertEqual(
                [(r["passed"], r["total"], r["trapped"]) for r in out],
                [
                    (2, 5, True),
                    (3, 3, False),
                    (2, 2, False),
                    (1, 2, True),
                    (1, 2, True),
                    (1, 4, False),
                ],
            )

            # Compare real single calls on the same binary without the capability.
            with (
                mock.patch.dict(experimental, clear=True),
                mock.patch.object(client, "run", wraps=client.run) as run,
            ):
                self.assertEqual(backend.eval_cases_batch(requests), out)
            self.assertEqual(run.call_count, 18)

    @unittest.skipUnless(has_native_batch_accel(), "requires vc-py")
    def test_memory_spelling_parity(self) -> None:
        ir = dict(
            _ADD_IR,
            memory_pages=1,
            func={
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_load8_u", "offset": 0},
                    {"op": "return"},
                ],
            },
        )
        rows = []
        for raw in ("ab00", "0xab00", "AB 00", "0xAB 00", "ab0", "zz", "0x", "0x0xab00"):
            for key in ("memory_hex", "expect_memory_hex"):
                case = dict(args=[0], expect=171, memory_hex="ab00", expect_memory_hex="ab00")
                case[key] = raw
                rows.append(dict(ir=ir, cases=[case]))
        for native in (False, True):
            with AccelBackend(prefer_native=native) as backend:
                self.assertEqual(backend.is_native, native)
                results = backend.eval_cases_batch(rows)
                self.assertEqual([r["passed"] for r in results], [1] * 8 + [0] * 8)

    @unittest.skipUnless(has_native_batch_accel(), "requires vc-py")
    def test_export_and_case_parity(self) -> None:
        identity = dict(
            _ADD_IR,
            export_name="identity",
            func={
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [{"op": "local_get", "index": 0}, {"op": "return"}],
            },
        )

        def request(arg, expect, **kwargs):
            return dict(ir=identity, cases=[dict(args=[arg], expect=expect)], **kwargs)

        rows = [
            request(2**31 - 1, 2**31 - 1),
            request(2**31, -(2**31)),
            request(dict(type="i32", value=2**31), -(2**31)),
            request(7, 9),
            request(7, dict(type="i32", value=7.5)),
            request(7, 7),
            request(7, 7, export="identity"),
            request(7, 7, export="other"),
        ]
        rows.append(dict(ir=identity, cases=[r["cases"][0] for r in rows[:6]]))
        for native in (True, False):
            with AccelBackend(prefer_native=native) as backend:
                self.assertEqual(backend.is_native, native)
                add = dict(_ADD_IR, export_name="sum")
                self.assertEqual(backend.execute_wasm(ir_module=add, args=[2, 3])["result"], 5)
                for source in (dict(ir_module=add), dict(wasm_bytes=backend.compile_wasm(add))):
                    self.assertEqual(
                        backend.execute_wasm(**source, args=[2, 3], export="sum")["result"], 5
                    )
                results = backend.eval_cases_batch(rows)
                for result, passed, row in zip(
                    results, [1, 0, 0, 0, 0, 1, 1, 0, 2], rows, strict=True
                ):
                    total = len(row["cases"])
                    self.assertEqual((result["passed"], result["total"]), (passed, total))
                    self.assertEqual(result["all_passed"], passed == total)
                    self.assertAlmostEqual(result["pass_rate"], passed / total)
                    self.assertFalse(result["trapped"])

    def test_batch_mock_dispatch_and_live_pyo3_parity(self) -> None:
        native = _MockNativeModule()
        self.assertTrue(has_native_batch_accel(native_module=native))
        self.assertFalse(has_native_batch_accel(native_module=types.SimpleNamespace()))

        client = _MockManifoldClient()
        backend = AccelBackend(client=client, native_module=native, prefer_native=True)
        mr = backend.mask_step_batch(
            [{"param_types": ["i32", "i32"], "result_type": "i32", "prefix_names": []}]
        )
        self.assertEqual(mr[0]["backend"], "native_pyo3")
        self.assertTrue(mr[0]["ok"])

        er = backend.eval_cases_batch([{"ir": _ADD_IR, "cases": [{"args": [2, 3], "expect": 5}]}])
        self.assertEqual(er[0]["backend"], "native_pyo3")
        self.assertTrue(er[0]["all_passed"])
        self.assertEqual(client.calls, [])

        # Live parity test when _vc_py v2 is installed in the current environment
        if not has_native_batch_accel():
            self.skipTest("native _vc_py batch extension not installed")

        i64_add_ir: dict[str, Any] = {
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": ["i64", "i64"], "results": ["i64"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i64_add"},
                    {"op": "return"},
                ],
            },
        }
        f32_mul_ir: dict[str, Any] = {
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": ["f32", "f32"], "results": ["f32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_mul"},
                    {"op": "return"},
                ],
            },
        }
        popcnt_import_ir: dict[str, Any] = {
            "program_ir_version": 2,
            "export_name": "run",
            "imports": [
                {
                    "module": "std.bits",
                    "name": "popcnt",
                    "sig": {"params": ["i32"], "results": ["i32"]},
                }
            ],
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
        mem_store_ir: dict[str, Any] = {
            "program_ir_version": 2,
            "export_name": "run",
            "memory_pages": 1,
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_store8", "offset": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "i32_load8_u", "offset": 0},
                    {"op": "return"},
                ],
            },
        }
        trap_div0_ir: dict[str, Any] = {
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_div_s"},
                    {"op": "return"},
                ],
            },
        }
        eval_reqs = [
            {"ir": _ADD_IR, "cases": [{"args": [20, 22], "expect": 42}]},
            {
                "ir": i64_add_ir,
                "cases": [
                    {
                        "args": [
                            {"type": "i64", "value": 10_000_000_000},
                            {"type": "i64", "value": 5_000_000_000},
                        ],
                        "expect": {"type": "i64", "value": 15_000_000_000},
                    }
                ],
            },
            {
                "ir": f32_mul_ir,
                "cases": [
                    {
                        "args": [
                            {"type": "f32", "value": 1.5},
                            {"type": "f32", "value": 4.0},
                        ],
                        "expect": {"type": "f32", "value": 6.0},
                    }
                ],
            },
            {
                "ir": popcnt_import_ir,
                "cases": [
                    {"args": [0b10110101], "expect": 5},
                    {"args": [0], "expect": 0},
                ],
            },
            {
                "ir": mem_store_ir,
                "cases": [
                    {
                        "args": [0, 0xAB],
                        "memory_hex": "0000000000000000",
                        "expect": 0xAB,
                        "expect_memory_hex": "ab000000",
                    }
                ],
            },
            {"ir": trap_div0_ir, "cases": [{"args": [10, 0], "expect": 0}]},
        ]
        mask_reqs = [
            {
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "prefix_names": ["local_get_0", "local_get_1", "i32_add", "return"],
                "decode": True,
            },
            {
                "param_types": ["i32"],
                "result_type": "i32",
                "helpers": [{"params": ["i32"], "results": ["i32"]}],
                "prefix_names": ["local_get_0"],
                "decode": False,
            },
        ]
        with (
            AccelBackend(prefer_native=True) as nat,
            AccelBackend(prefer_native=False) as sub,
        ):
            self.assertTrue(nat.is_native)
            mask_reqs.append({"param_types": [], "locals": []})
            nat_m = nat.mask_step_batch(mask_reqs)
            for native, fallback in zip(nat_m, sub.mask_step_batch(mask_reqs), strict=True):
                for key in ("valid_mask", "is_finished", "module"):
                    self.assertEqual(native[key], fallback[key], key)
            self.assertNotIn("local_get_0", nat_m[-1]["valid_token_names"])
            self.assertTrue(nat_m[0]["ok"] and nat_m[0]["is_finished"])
            self.assertIsNotNone(nat_m[0]["module"])
            self.assertTrue(nat_m[1]["ok"] and not nat_m[1]["is_finished"])
            self.assertIn("valid_token_names", nat_m[1])

            nat_e = nat.eval_cases_batch(eval_reqs)
            sub_e = sub.eval_cases_batch(eval_reqs)
            for idx, (nr, sr) in enumerate(zip(nat_e, sub_e, strict=True)):
                self.assertEqual(nr["all_passed"], sr["all_passed"], f"idx={idx}")
                self.assertEqual(nr["passed"], sr["passed"], f"idx={idx}")
                self.assertEqual(nr["trapped"], sr["trapped"], f"idx={idx}")
            self.assertTrue(all(nat_e[i]["all_passed"] for i in range(5)))
            self.assertTrue(nat_e[5]["trapped"] and not nat_e[5]["all_passed"])

    def test_iter_native_so_candidates_discovers_both_wheel_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "site-packages"
            pkg_so = sp / "vectorcompiler" / "_vc_py.abi3.so"
            top_so = sp / "_vc_py" / "_vc_py.abi3.so"
            pkg_so.parent.mkdir(parents=True)
            top_so.parent.mkdir(parents=True)
            pkg_so.write_bytes(b"")
            top_so.write_bytes(b"")
            with (
                mock.patch(
                    "vectorcompiler.native_accel.site.getsitepackages", return_value=[str(sp)]
                ),
                mock.patch(
                    "vectorcompiler.native_accel.site.getusersitepackages", return_value=str(sp)
                ),
            ):
                found = _iter_native_so_candidates()
            self.assertEqual([p.resolve() for p in found], [pkg_so.resolve(), top_so.resolve()])

    def test_has_native_ed25519_helper(self) -> None:
        self.assertFalse(has_native_ed25519(native_module=_MockNativeModule()))
        full = types.SimpleNamespace(
            generate_ed25519_keypair=lambda: ("", ""),
            sign_dsse_ed25519=lambda pt, payload, sk: "",
            verify_dsse_ed25519=lambda env, pk, pt: b"",
        )
        self.assertTrue(has_native_ed25519(native_module=full))

    def test_native_ed25519_dsse_roundtrip_and_tamper(self) -> None:
        if not has_native_ed25519():
            self.skipTest("native _vc_py Ed25519 bindings not installed")
        mod = _try_import_native()
        self.assertIsNotNone(mod)
        assert mod is not None
        payload_type = "application/vnd.vectorcompiler.attestation+json"
        payload = b'{"kind":"custom_attestation","subject":"demo_pipeline","passed":true}'
        sk_hex, pk_hex = mod.generate_ed25519_keypair()
        env_json = mod.sign_dsse_ed25519(payload_type, payload, sk_hex)
        decoded = mod.verify_dsse_ed25519(env_json, pk_hex, payload_type)
        self.assertEqual(bytes(decoded), payload)

        with self.assertRaises(ValueError):
            mod.verify_dsse_ed25519(env_json, pk_hex, "application/vnd.vectorcompiler.other+json")

        tampered = json.loads(env_json)
        raw = bytearray(base64.b64decode(tampered["payload"]))
        raw[0] ^= 0x01
        tampered["payload"] = base64.b64encode(bytes(raw)).decode("ascii")
        with self.assertRaises(ValueError):
            mod.verify_dsse_ed25519(json.dumps(tampered), pk_hex, payload_type)

        _, pk2_hex = mod.generate_ed25519_keypair()
        with self.assertRaises(ValueError):
            mod.verify_dsse_ed25519(env_json, pk2_hex, payload_type)


if __name__ == "__main__":
    unittest.main()
