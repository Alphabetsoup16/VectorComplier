"""Unit tests for Wave 5 Pillar #6 (`native_accel.py` PyO3 bridge & `ManifoldClient` fallback)."""

from __future__ import annotations

import json
import os
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from vectorcompiler.native_accel import AccelBackend, _find_vectorc_binary, has_native_accel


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
        self.assertEqual(mask_kwargs["num_locals"], 1)
        self.assertEqual(mask_kwargs["memory_pages"], 2)
        self.assertTrue(mask_kwargs["allow_memory"])
        self.assertFalse(mask_kwargs["decode"])
        self.assertNotIn("token_ids", mask_kwargs)
        self.assertNotIn("max_tokens", mask_kwargs)
        self.assertNotIn("locals", mask_kwargs)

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

        res = backend.execute_wasm(ir_module=_ADD_IR, args=[5, 6], fuel=20_000)
        self.assertEqual(res["result"], 11)
        self.assertEqual(res["backend"], "manifold_subprocess")
        self.assertIn("ir", client.calls[1][1])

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


if __name__ == "__main__":
    unittest.main()
