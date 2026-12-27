"""Streaming NDJSON logit-masking oracle client (`manifold mask-server`)."""

from __future__ import annotations

import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

from .client import ManifoldError, find_manifold_binary


def _mask_import(imp: dict[str, Any]) -> dict[str, Any]:
    """MaskImportInput represents only i32 parameters and one integer result."""
    if "sig" in imp:
        sig = imp["sig"]
        if not isinstance(sig, dict) or not isinstance(sig.get("params"), list):
            raise ValueError("mask import requires a parameter list")
        if any(t != "i32" for t in sig["params"]) or sig.get("results") not in (["i32"], ["i64"]):
            raise ValueError("mask import requires i32 parameters and one i32 or i64 result")
        return {
            "module": imp["module"],
            "name": imp["name"],
            "params": len(sig["params"]),
            "result": sig["results"][0],
        }
    count = imp.get("params")
    if type(count) is not int or count < 0 or imp.get("result", "i32") not in ("i32", "i64"):
        raise ValueError("invalid compact mask import")
    return imp


def _project_dependencies(request: dict[str, Any]) -> None:
    """Project declarations in a fresh wire request without changing caller data."""
    if request.get("imports"):
        request["imports"] = [_mask_import(i) for i in request["imports"]]
    if request.get("helpers"):
        if request.get("mode", "i32_core") != "typed_wasm":
            raise ValueError("mask helpers require typed_wasm mode")
        request["helpers"] = [h.get("sig", h) for h in request["helpers"]]


def _restore_helpers(module: Any, helpers: list[dict[str, Any]] | None) -> None:
    # The server emits placeholder bodies for signatures. Use the real bodies
    # where supplied, preserving indices in mixed compact/full declarations.
    if not isinstance(module, dict) or not helpers:
        return
    slots = module.get("helpers")
    if not isinstance(slots, list) or len(slots) != len(helpers):
        raise ValueError("decoded module did not preserve declared helper slots")
    for index, helper in enumerate(helpers):
        if "sig" in helper:
            if "body" not in helper:
                raise ValueError("full helper declaration requires a body")
            if slots[index].get("sig") != helper["sig"]:
                raise ValueError(f"decoded helper signature mismatch at slot {index}")
            slots[index] = deepcopy(helper)


class MaskOracle:
    """Persistent NDJSON client over `manifold mask-server` for constrained decoding."""

    def __init__(
        self,
        *,
        mode: str = "i32_core",
        num_params: int = 2,
        num_locals: int = 0,
        allow_memory: bool = False,
        allow_arena: bool = False,
        memory_pages: int | None = None,
        max_body_tokens: int = 16,
        max_control_depth: int = 2,
        imports: list[dict[str, Any]] | None = None,
        helpers: list[dict[str, Any]] | None = None,
        i32_lits: list[int] | None = None,
        i64_lits: list[int] | None = None,
        binary: str | Path | None = None,
        cwd: str | Path | None = None,
    ) -> None:
        self.mode = mode
        self.num_params = num_params
        self.num_locals = num_locals
        self.allow_memory = allow_memory
        self.allow_arena = allow_arena
        self.memory_pages = memory_pages
        self.max_body_tokens = max_body_tokens
        self.max_control_depth = max_control_depth
        self.imports = list(imports or [])
        self.helpers = list(helpers or [])
        self.i32_lits = [int(v) for v in (i32_lits or [])][:8]
        self.i64_lits = [int(v) for v in (i64_lits or [])][:4]

        cmd = [*find_manifold_binary(binary), "mask-server"]
        env = {**os.environ, "RUST_LOG": os.environ.get("RUST_LOG", "warn")}
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

    def __enter__(self) -> MaskOracle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._proc.poll() is None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def query(
        self,
        prefix_tokens: list[int] | None = None,
        *,
        prefix_names: list[str] | None = None,
        decode: bool = True,
        require_helper_bodies: bool = False,
        **config: Any,
    ) -> dict[str, Any]:
        """Query the mask with prefix IDs or names and optional per-query configuration."""
        if prefix_tokens is not None and prefix_names is not None:
            raise ValueError("provide prefix_tokens or prefix_names")
        req: dict[str, Any] = {
            "mode": self.mode,
            "num_params": self.num_params,
            "num_locals": self.num_locals,
            "allow_memory": self.allow_memory,
            "max_body_tokens": self.max_body_tokens,
            "max_control_depth": self.max_control_depth,
            "imports": self.imports,
            "helpers": self.helpers,
            "prefix_tokens": [int(t) for t in (prefix_tokens or [])],
            "decode": decode,
        }
        if prefix_names is not None:
            req["prefix_names"] = list(prefix_names)
        if self.allow_arena:
            req["allow_arena"] = True
        if self.memory_pages is not None:
            req["memory_pages"] = self.memory_pages
        if self.i32_lits:
            req["i32_lits"] = self.i32_lits
        if self.i64_lits:
            req["i64_lits"] = self.i64_lits
        req.update(config)
        helpers = req.get("helpers")
        if require_helper_bodies and helpers and any("body" not in h for h in helpers):
            raise ValueError("executable mask output requires helper bodies")
        _project_dependencies(req)
        resp = self._request(req)
        _restore_helpers((resp.get("result") or resp).get("module"), helpers)
        return resp

    def _request(self, req: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr = self._proc.stderr.read() if self._proc.stderr is not None else ""
            raise ManifoldError(f"manifold mask-server closed unexpectedly: {stderr.strip()}")
        resp = json.loads(line)
        if not resp.get("ok", False):
            raise ManifoldError(resp.get("error", "mask-server request failed"))
        return cast(dict[str, Any], resp)

    def step_logits(
        self,
        prefix_tokens: list[int],
        logits: Any,
        *,
        fill_value: float = -1e9,
        decode: bool = False,
    ) -> tuple[dict[str, Any], Any]:
        """Query the exact valid mask for `prefix_tokens` and mask `logits` in one call."""
        resp = self.query(prefix_tokens, decode=decode)
        return resp, apply_mask_to_logits(logits, resp["mask"], fill_value=fill_value)


def apply_mask_to_logits(logits: Any, mask: list[bool], fill_value: float = -1e9) -> Any:
    """Apply a boolean mask `[vocab_size]` to logits (supports Python lists, NumPy, MLX, PyTorch)."""
    if isinstance(logits, list):
        return [float(v) if m else float(fill_value) for v, m in zip(logits, mask)]

    mod = type(logits).__module__
    if mod.startswith("numpy"):
        import numpy as np

        m_arr = np.asarray(mask, dtype=bool)
        out = np.array(logits, copy=True)
        out[..., ~m_arr] = fill_value
        return out
    if mod.startswith("mlx"):
        import mlx.core as mx

        mx_mask = mx.array(mask)
        return mx.where(mx_mask, logits, mx.array(fill_value, dtype=logits.dtype))
    if mod.startswith("torch"):
        import torch

        m_t = torch.tensor(mask, dtype=torch.bool, device=logits.device)
        return logits.masked_fill(~m_t, fill_value)

    # Generic iterable fallback
    return [float(v) if m else float(fill_value) for v, m in zip(logits, mask)]
