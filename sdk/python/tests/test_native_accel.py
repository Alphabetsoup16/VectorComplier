"""Unit tests for Wave 5 Pillar #6 (`native_accel.py` PyO3 bridge & `ManifoldClient` fallback)."""

from __future__ import annotations

import base64
import json
import types
import unittest
from typing import Any

from vectorcompiler.native_accel import AccelBackend, has_native_accel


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
        return {"valid_mask": [True, True, False], "vocab_size": 3}

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("call_tool", (name, arguments)))
        return {"wasm_b64": base64.b64encode(b"\x00asm\x01\x00\x00\x00subproc").decode("ascii")}

    def run(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("run", kwargs))
        return {"ok": True, "result": sum(kwargs.get("args") or [])}

    def close(self) -> None:
        self.closed = True


class NativeAccelTest(unittest.TestCase):
    def test_detection_helper(self) -> None:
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
        backend = AccelBackend(client=client, native_module=None, prefer_native=True)

        self.assertFalse(backend.is_native)
        self.assertEqual(backend.backend_name, "manifold_subprocess")

        m = backend.mask_step(["i32"], "i32", [3])
        self.assertEqual(m["backend"], "manifold_subprocess")
        self.assertEqual(m["valid_mask"], [True, True, False])

        wasm = backend.compile_wasm({"program_ir_version": 2})
        self.assertEqual(wasm, b"\x00asm\x01\x00\x00\x00subproc")

        res = backend.execute_wasm(ir_module={"program_ir_version": 2}, args=[5, 6], fuel=20_000)
        self.assertEqual(res["result"], 11)
        self.assertEqual(res["backend"], "manifold_subprocess")
        self.assertEqual([c[0] for c in client.calls], ["mask", "call_tool", "run"])

        # prefer_native=False forces fallback even when a native module is provided
        forced_fallback = AccelBackend(
            client=client, native_module=_MockNativeModule(), prefer_native=False
        )
        self.assertFalse(forced_fallback.is_native)

        with self.assertRaises(ValueError):
            backend.execute_wasm(args=[1, 2])


if __name__ == "__main__":
    unittest.main()
