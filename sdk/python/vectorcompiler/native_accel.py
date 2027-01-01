"""Opt-in native PyO3 accelerator bridge with transparent `ManifoldClient` fallback (Wave 5 Pillar #6).

Detects whether the optional standalone ``crates/vc-py`` extension module
(``vectorcompiler._vc_py``) has been built and installed. When available,
hot-path calls (``mask_step``, ``compile_wasm``, ``execute_wasm``) run directly
in-process via PyO3 without subprocess IPC; when absent, ``AccelBackend``
transparently falls back to ``ManifoldClient``.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import site
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from itertools import groupby, islice
from math import isfinite
from pathlib import Path
from typing import Any, Literal

from .client import ManifoldClient, ManifoldError, find_manifold_binary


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


def _iter_native_so_candidates() -> list[Path]:
    roots: list[str] = []
    try:
        roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_sp = site.getusersitepackages()
        if user_sp:
            roots.append(user_sp)
    except Exception:
        pass
    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        base = Path(root)
        for pattern in (
            "vectorcompiler/_vc_py*.so",
            "vectorcompiler/_vc_py*.pyd",
            "_vc_py/_vc_py*.so",
            "_vc_py/_vc_py*.pyd",
        ):
            for cand in sorted(base.glob(pattern)):
                resolved = cand.resolve()
                if resolved.is_file() and resolved not in seen:
                    seen.add(resolved)
                    found.append(cand)
    return found


def _try_import_native() -> Any | None:
    for mod_name in ("vectorcompiler._vc_py", "_vc_py"):
        try:
            return importlib.import_module(mod_name)
        except ImportError:
            continue
    for so_path in _iter_native_so_candidates():
        spec = importlib.util.spec_from_file_location("vectorcompiler._vc_py", so_path)
        if spec is None or spec.loader is None:
            continue
        try:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception:
            continue
        sys.modules["vectorcompiler._vc_py"] = module
        return module
    return None


def has_native_accel(*, native_module: Any | None = None) -> bool:
    """Return ``True`` when the optional ``vectorcompiler._vc_py`` PyO3 extension is available."""
    mod = native_module if native_module is not None else _try_import_native()
    if mod is None:
        return False
    return all(
        callable(getattr(mod, name, None)) for name in ("mask_step", "compile_wasm", "execute_wasm")
    )


def has_native_ed25519(*, native_module: Any | None = None) -> bool:
    """Return ``True`` when ``_vc_py`` exposes generic Ed25519 ``DSSEv1`` bindings."""
    mod = native_module if native_module is not None else _try_import_native()
    if mod is None:
        return False
    return all(
        callable(getattr(mod, name, None))
        for name in ("generate_ed25519_keypair", "sign_dsse_ed25519", "verify_dsse_ed25519")
    )


def has_native_batch_accel(*, native_module: Any | None = None) -> bool:
    """Return ``True`` when ``_vc_py`` exposes batched GIL-released mask/verify endpoints."""
    mod = native_module if native_module is not None else _try_import_native()
    if mod is None:
        return False
    return all(
        callable(getattr(mod, name, None)) for name in ("mask_step_batch", "eval_cases_batch")
    )


def _case_memory_options(case: Mapping[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if case.get("memory_hex") is not None:
        options["memory_hex"] = str(case["memory_hex"])
    if case.get("expect_memory_hex") is not None:
        expected = str(case["expect_memory_hex"])
        options["expect_memory_hex"] = expected
        options["read_memory_len"] = int(case.get("read_memory_len") or max(8, len(expected) // 2))
    elif case.get("read_memory_len") is not None:
        options["read_memory_len"] = int(case["read_memory_len"])
    return options


def _case_typed_args(case: Mapping[str, Any]) -> list[dict[str, Any]]:
    args = []
    for arg in case.get("args") or []:
        if isinstance(arg, Mapping) and "type" in arg:
            kind, value = arg["type"], arg.get("value")
        else:
            kind, value = "i32", arg
        if isinstance(value, float) and not isfinite(value):
            # JSON has no non-finite numbers. Null lets Manifold reject this row.
            value = None
        args.append({"type": kind, "value": value})
    return args


def _batch_size_for_memory(options: Mapping[str, Any], total: int) -> int:
    if not options:
        return total
    read_len = options.get("read_memory_len")
    if read_len is None or read_len < 0:
        read_len = max(64, len(options.get("expect_memory_hex", "")) // 2)
    else:
        read_len = min(65_536, max(1, read_len))
    row_hex_len = max(2 * read_len, len(options.get("memory_hex", "")))
    # Budget for the response's per-row readbacks and the extra copy of row zero.
    return max(1, (1024 * 1024) // row_hex_len - 1)


def _case_matches(output: Mapping[str, Any], case: Mapping[str, Any]) -> bool:
    if not output.get("ok") or output.get("trapped"):
        return False
    if case.get("expect_memory_hex") is not None and not output.get("matched_expect"):
        return False

    got = output.get("result_scalar") or {}
    value = got.get("value")
    want = case.get("expect")
    if value is None:
        return False
    if not isinstance(want, Mapping):
        return type(want) in (int, float) and value == want
    ty, expected = want.get("type"), want.get("value")
    if got.get("type") != ty or expected is None:
        return False
    if ty in ("i32", "i64"):
        return type(expected) is int and value == expected
    return type(expected) in (int, float) and abs(float(value) - float(expected)) <= 1e-4


def _run_case_group(
    client: Any,
    options: dict[str, Any],
    cases: list[Mapping[str, Any]],
    *,
    can_batch: bool,
) -> Iterator[Mapping[str, Any]]:
    if can_batch and len(cases) > 1:
        try:
            response = client.run(
                **options,
                cases=[{"typed_args": _case_typed_args(case)} for case in cases],
                continue_on_error=True,
            )
        except ManifoldError:
            # The server reports row errors in the response. A request error
            # cannot establish any passing row.
            return
        rows = response.get("batch_results") if isinstance(response, Mapping) else None
        if (
            isinstance(rows, list)
            and len(rows) == len(cases)
            and all(
                isinstance(row, Mapping) and row.get("index") == i for i, row in enumerate(rows)
            )
        ):
            yield from rows
        return

    for case in cases:
        try:
            output = client.run(**options, typed_args=_case_typed_args(case))
        except ManifoldError as exc:
            detail = str(exc).lower()
            yield {"trapped": "trap" in detail or "wall-clock timeout exceeded" in detail}
        else:
            yield output if isinstance(output, Mapping) else {}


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
            "locals": loc_list or [],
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
        export: str | None = None,
        fuel: int = 50_000,
        max_wall_ms: int | None = 5_000,
    ) -> dict[str, Any]:
        """Execute Wasm module (or IR module) with deterministic fuel/wall limits."""
        if export is None:
            export = str(ir_module.get("export_name", "run")) if ir_module is not None else "run"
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
        options: dict[str, Any] = {"export": export, "fuel": int(fuel)}
        if max_wall_ms is not None:
            options["wall_ms"] = max_wall_ms
        if ir_module is not None:
            raw = client.run(
                args=arg_list,
                ir=dict(ir_module),
                **options,
            )
        else:
            assert wasm_bytes is not None
            with tempfile.TemporaryDirectory() as tmpd:
                wasm_path = Path(tmpd) / "module.wasm"
                wasm_path.write_bytes(bytes(wasm_bytes))
                raw = client.run(
                    args=arg_list,
                    wasm_path=str(wasm_path),
                    **options,
                )
        out = dict(raw) if isinstance(raw, Mapping) else {"ok": True, "result": raw}
        if "result" not in out:
            if out.get("result_i32") is not None:
                out["result"] = out["result_i32"]
            elif isinstance(out.get("result_scalar"), Mapping) and "value" in out["result_scalar"]:
                out["result"] = out["result_scalar"]["value"]
        out.setdefault("backend", "manifold_subprocess")
        return out

    def mask_step_batch(self, requests: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Evaluate a batch of mask requests in parallel via PyO3 or fall back per item."""
        req_list = [dict(r) for r in requests]
        if not req_list:
            return []
        if self._native is not None and has_native_batch_accel(native_module=self._native):
            raw = self._native.mask_step_batch(json.dumps(req_list, separators=(",", ":")))
            parsed = json.loads(raw)
            out: list[dict[str, Any]] = []
            for item in parsed:
                entry = (
                    dict(item) if isinstance(item, Mapping) else {"ok": False, "error": str(item)}
                )
                entry.setdefault("backend", "native_pyo3")
                out.append(entry)
            return out

        results: list[dict[str, Any]] = []
        for req in req_list:
            # Use the full typed mask protocol, including named prefixes and helpers.
            req["mode"] = "typed_wasm"
            tokens = req.pop("token_ids", [])
            req["prefix_tokens"] = [] if "prefix_names" in req else tokens
            req.setdefault("max_body_tokens", req.pop("max_tokens", 48))
            req.setdefault("max_control_depth", 6)
            req.setdefault("decode", False)
            try:
                res = dict(self._get_client().mask(**req))
                res["valid_mask"] = res["mask"]
                res["is_finished"] = res["finished"]
            except ManifoldError as exc:
                res = {"ok": False, "error": str(exc)}
            res["backend"] = "manifold_subprocess"
            results.append(res)
        return results

    def eval_cases_batch(self, requests: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Compile once and verify candidate IR modules across all cases via PyO3 or fallback."""
        req_list = [dict(r) for r in requests]
        if not req_list:
            return []
        if self._native is not None and has_native_batch_accel(native_module=self._native):
            raw = self._native.eval_cases_batch(json.dumps(req_list, separators=(",", ":")))
            parsed = json.loads(raw)
            out: list[dict[str, Any]] = []
            for item in parsed:
                entry = (
                    dict(item)
                    if isinstance(item, Mapping)
                    else {"all_passed": False, "pass_rate": 0.0, "trapped": False, "passed": 0}
                )
                entry.setdefault("backend", "native_pyo3")
                out.append(entry)
            return out

        client = self._get_client()
        can_batch = "vectorcompiler/run_case_errors" in (
            getattr(client, "server_info", {}).get("capabilities", {}).get("experimental", {})
        )
        results = []
        for req in req_list:
            ir_mod = req.get("ir")
            cases = list(req.get("cases") or [])
            total = len(cases)
            declared = ir_mod.get("export_name", "run") if isinstance(ir_mod, Mapping) else None
            export = req.get("export", declared)
            if not isinstance(ir_mod, Mapping) or total == 0 or export != declared:
                results.append(
                    {
                        "all_passed": False,
                        "pass_rate": 0.0,
                        "trapped": False,
                        "passed": 0,
                        "total": total,
                        "backend": "manifold_subprocess",
                    }
                )
                continue
            options: dict[str, Any] = {
                "ir": dict(ir_mod),
                "export": export,
                "fuel": int(req.get("fuel", 300_000)),
                "link_builtin": bool(ir_mod.get("imports")),
                "trace": False,
            }
            wall_ms = req.get("max_wall_ms", 5_000)
            if wall_ms is not None:
                options["wall_ms"] = wall_ms

            passed = 0
            trapped = False
            # Memory settings apply to the entire Rust batch. Group consecutive
            # rows with identical settings to keep their execution order.
            for memory, group in groupby(cases, key=_case_memory_options):
                run_options = {**options, **memory}
                batch_size = _batch_size_for_memory(memory, total) if can_batch else 1
                while rows := list(islice(group, batch_size)):
                    outputs = _run_case_group(client, run_options, rows, can_batch=can_batch)
                    for output, case in zip(outputs, rows, strict=False):
                        trapped |= bool(output.get("trapped"))
                        passed += _case_matches(output, case)
            results.append(
                {
                    "all_passed": passed == total,
                    "pass_rate": passed / total,
                    "trapped": trapped,
                    "passed": passed,
                    "total": total,
                    "backend": "manifold_subprocess",
                }
            )
        return results
