"""Opt-in native PyO3 accelerator bridge with transparent `ManifoldClient` fallback (Wave 5 Pillar #6).

Detects whether the optional standalone ``crates/vc-py`` extension module
(``vectorcompiler._vc_py``) has been built and installed. When available,
hot-path calls (``mask_step``, ``compile_wasm``, ``execute_wasm``) run directly
in-process via PyO3 without subprocess IPC; when absent, ``AccelBackend``
transparently falls back to ``ManifoldClient``.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from .client import ManifoldClient, find_manifold_binary


def _find_vectorc_binary() -> str:
    """Locate the `vectorc` CLI executable for fallback IR -> Wasm compilation."""
    env_bin = os.environ.get("VECTORC_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin

    manifold_cmd = find_manifold_binary()
    if manifold_cmd and Path(manifold_cmd[0]).is_file():
        sibling = Path(manifold_cmd[0]).with_name("vectorc")
        if sibling.is_file():
            return str(sibling)

    repo = Path(__file__).resolve().parents[3]
    for profile in ("release", "debug"):
        cand = repo / "target" / profile / "vectorc"
        if cand.is_file():
            return str(cand)

    local_bin = Path.home() / ".local" / "bin" / "vectorc"
    if local_bin.is_file():
        return str(local_bin)

    which_bin = shutil.which("vectorc")
    if which_bin:
        return which_bin

    raise FileNotFoundError(
        "vectorc binary not found for fallback compile_wasm; build via `cargo build --release -p vc-cli` "
        "or set VECTORC_BIN"
    )


def _try_import_native() -> Any | None:
    for mod_name in ("vectorcompiler._vc_py", "_vc_py"):
        try:
            return importlib.import_module(mod_name)
        except ImportError:
            continue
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
        mask_kwargs: dict[str, Any] = {
            "mode": "typed_wasm",
            "num_params": len(p_types),
            "num_locals": len(loc_list) if loc_list is not None else 0,
            "param_types": p_types,
            "result_type": str(result_type),
            "prefix_tokens": t_ids,
            "max_body_tokens": int(max_tokens),
            "max_control_depth": int(max_control_depth),
            "allow_arena": bool(allow_arena),
            "allow_memory": bool(allow_arena or (memory_pages is not None and memory_pages > 0)),
            "decode": False,
        }
        if memory_pages is not None and int(memory_pages) >= 1:
            mask_kwargs["memory_pages"] = int(memory_pages)
        raw = client.mask(**mask_kwargs)
        out = dict(raw) if isinstance(raw, Mapping) else {"result": raw}
        if "valid_mask" not in out and "mask" in out:
            out["valid_mask"] = out["mask"]
        if "is_finished" not in out and "finished" in out:
            out["is_finished"] = out["finished"]
        out.setdefault("backend", "manifold_subprocess")
        return out

    def compile_wasm(self, ir_module: Mapping[str, Any]) -> bytes:
        """Validate and lower Program IR v2 mapping to core Wasm bytes."""
        if self._native is not None:
            raw = self._native.compile_wasm(json.dumps(dict(ir_module), sort_keys=True))
            return bytes(raw)

        vectorc_bin = _find_vectorc_binary()
        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            ir_path = tmp / "module.vcir"
            wasm_path = tmp / "module.wasm"
            ir_path.write_text(json.dumps(dict(ir_module), sort_keys=True), encoding="utf-8")
            proc = subprocess.run(
                [vectorc_bin, "compile", "--input", str(ir_path), "--output", str(wasm_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip()
                raise RuntimeError(f"Fallback vectorc compile failed ({proc.returncode}): {detail}")
            return wasm_path.read_bytes()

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
        if ir_module is not None:
            raw = client.run(
                args=arg_list,
                ir=dict(ir_module),
                fuel=int(fuel),
            )
        else:
            assert wasm_bytes is not None
            with tempfile.TemporaryDirectory() as tmpd:
                wasm_path = Path(tmpd) / "module.wasm"
                wasm_path.write_bytes(bytes(wasm_bytes))
                raw = client.run(
                    args=arg_list,
                    wasm_path=str(wasm_path),
                    fuel=int(fuel),
                )
        out = dict(raw) if isinstance(raw, Mapping) else {"ok": True, "result": raw}
        if "result" not in out:
            if out.get("result_i32") is not None:
                out["result"] = out["result_i32"]
            elif isinstance(out.get("result_scalar"), Mapping) and "value" in out["result_scalar"]:
                out["result"] = out["result_scalar"]["value"]
        out.setdefault("backend", "manifold_subprocess")
        return out
