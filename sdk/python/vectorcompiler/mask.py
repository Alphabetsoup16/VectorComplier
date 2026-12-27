"""Streaming NDJSON logit-masking oracle client (`manifold mask-server`)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, cast

from .client import ManifoldError, find_manifold_binary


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

    def query(self, prefix_tokens: list[int], *, decode: bool = True) -> dict[str, Any]:
        """Return valid next-token boolean mask and decoded module (once finished)."""
        req: dict[str, Any] = {
            "mode": self.mode,
            "num_params": self.num_params,
            "num_locals": self.num_locals,
            "allow_memory": self.allow_memory,
            "max_body_tokens": self.max_body_tokens,
            "max_control_depth": self.max_control_depth,
            "imports": self.imports,
            "helpers": self.helpers,
            "prefix_tokens": [int(t) for t in prefix_tokens],
            "decode": decode,
        }
        if self.allow_arena:
            req["allow_arena"] = True
        if self.memory_pages is not None:
            req["memory_pages"] = self.memory_pages
        if self.i32_lits:
            req["i32_lits"] = self.i32_lits
        if self.i64_lits:
            req["i64_lits"] = self.i64_lits
        return self._request(req)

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
