"""Opt-in native PyO3 accelerator bridge with transparent `ManifoldClient` fallback (Wave 5 Pillar #6).

Detects whether the optional standalone ``crates/vc-py`` extension module
(``vectorcompiler._vc_py``) has been built and installed. When available,
hot-path calls (``mask_step``, ``compile_wasm``, ``execute_wasm``) run directly
in-process via PyO3 without subprocess IPC; when absent, ``AccelBackend``
transparently falls back to ``ManifoldClient``.
"""

from __future__ import annotations

import base64
import importlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from .client import ManifoldClient


def _try_import_native() -> Any | None:
    try:
        return importlib.import_module("vectorcompiler._vc_py")
    except ImportError:
        return None


def has_native_accel(*, native_module: Any | None = None) -> bool:
    """Return ``True`` when the optional ``vectorcompiler._vc_py`` PyO3 extension is available."""
    mod = native_module if native_module is not None else _try_import_native()
    if mod is None:
        return False
    return all(
        callable(getattr(mod, name, None)) for name in ("mask_step", "compile_wasm", "execute_wasm")
    )


class AccelBackend:
    """Unified interface dispatching to PyO3 ``_vc_py`` when present or ``ManifoldClient`` fallback."""

    def __init__(
        self,
        *,
        client: ManifoldClient | Any | None = None,
        native_module: Any | None = None,
        prefer_native: bool = True,
    ) -> None:
        self._client = client
        self._owns_client = False
        self._native: Any | None = None
        if prefer_native:
            candidate = native_module if native_module is not None else _try_import_native()
            if candidate is not None and has_native_accel(native_module=candidate):
                self._native = candidate

    @property
    def is_native(self) -> bool:
        return self._native is not None

    @property
    def backend_name(self) -> Literal["native_pyo3", "manifold_subprocess"]:
        return "native_pyo3" if self._native is not None else "manifold_subprocess"

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = ManifoldClient()
            self._owns_client = True
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            close_fn = getattr(self._client, "close", None)
            if callable(close_fn):
                close_fn()
            self._client = None
            self._owns_client = False

    def __enter__(self) -> AccelBackend:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def mask_step(
        self,
        param_types: Sequence[str],
        result_type: str,
        token_ids: Sequence[int],
        *,
        locals: Sequence[str] | None = None,
        memory_pages: int | None = None,
        max_tokens: int = 48,
        max_control_depth: int = 3,
        allow_arena: bool = False,
    ) -> dict[str, Any]:
        """Compute next valid Macro-IR token mask via native PyO3 or ``ManifoldClient.mask``."""
        p_types = [str(t) for t in param_types]
        t_ids = [int(t) for t in token_ids]
        loc_list = [str(t) for t in locals] if locals is not None else None

        if self._native is not None:
            res = self._native.mask_step(
                p_types,
                str(result_type),
                t_ids,
                loc_list,
                memory_pages,
                int(max_tokens),
                int(max_control_depth),
                bool(allow_arena),
            )
            out = dict(res)
            out.setdefault("backend", "native_pyo3")
            return out

        client = self._get_client()
        raw = client.mask(
            param_types=p_types,
            result_type=str(result_type),
            token_ids=t_ids,
            locals=loc_list,
            memory_pages=memory_pages,
            max_tokens=int(max_tokens),
            max_control_depth=int(max_control_depth),
            allow_arena=bool(allow_arena),
        )
        out = dict(raw) if isinstance(raw, Mapping) else {"result": raw}
        out.setdefault("backend", "manifold_subprocess")
        return out

    def compile_wasm(self, ir_module: Mapping[str, Any]) -> bytes:
        """Validate and lower Program IR v2 mapping to core Wasm bytes."""
        if self._native is not None:
            raw = self._native.compile_wasm(json.dumps(dict(ir_module), sort_keys=True))
            return bytes(raw)

        client = self._get_client()
        resp = client.call_tool("manifold_lower", {"ir": dict(ir_module)})
        if isinstance(resp, (bytes, bytearray)):
            return bytes(resp)
        if isinstance(resp, Mapping):
            if isinstance(resp.get("wasm_bytes"), (bytes, bytearray)):
                return bytes(resp["wasm_bytes"])
            if isinstance(resp.get("wasm_b64"), str):
                return base64.b64decode(resp["wasm_b64"].encode("ascii"))
            if isinstance(resp.get("wasm_hex"), str):
                return bytes.fromhex(resp["wasm_hex"])
        raise RuntimeError(f"Fallback manifold_lower returned unexpected payload: {type(resp)}")

    def execute_wasm(
        self,
        *,
        wasm_bytes: bytes | None = None,
        ir_module: Mapping[str, Any] | None = None,
        args: Sequence[int] = (),
        export: str = "run",
        fuel: int = 50_000,
        max_wall_ms: int | None = 5_000,
    ) -> dict[str, Any]:
        """Execute Wasm module (or IR module) with deterministic fuel/wall limits."""
        arg_list = [int(a) for a in args]
        if self._native is not None:
            raw_wasm = wasm_bytes
            if raw_wasm is None:
                if ir_module is None:
                    raise ValueError("execute_wasm requires either `wasm_bytes` or `ir_module`")
                raw_wasm = self.compile_wasm(ir_module)
            value = self._native.execute_wasm(
                bytes(raw_wasm),
                arg_list,
                str(export),
                int(fuel),
                max_wall_ms,
            )
            return {
                "ok": True,
                "result": int(value),
                "backend": "native_pyo3",
            }

        client = self._get_client()
        if ir_module is None and wasm_bytes is None:
            raise ValueError("execute_wasm requires either `wasm_bytes` or `ir_module`")
        raw = client.run(
            args=arg_list,
            ir=dict(ir_module) if ir_module is not None else None,
            fuel=int(fuel),
        )
        out = dict(raw) if isinstance(raw, Mapping) else {"ok": True, "result": raw}
        out.setdefault("backend", "manifold_subprocess")
        return out
