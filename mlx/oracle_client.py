"""Persistent NDJSON client for ``vectorc serve-oracle``.

Allows Python/MLX loops (dataset generation, evaluation, and CEM latent search)
to validate, lower to Wasm, and execute thousands of candidate programs per second
in a single Rust process without subprocess spawn overhead.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def find_vectorc_binary(root: Path | None = None) -> list[str]:
    env_bin = os.environ.get("VECTORC_BIN")
    if env_bin:
        return [env_bin]
    r = root or repo_root()
    release_bin = r / "target" / "release" / "vectorc"
    if release_bin.is_file():
        return [str(release_bin)]
    debug_bin = r / "target" / "debug" / "vectorc"
    if debug_bin.is_file():
        return [str(debug_bin)]
    return ["cargo", "run", "--locked", "-p", "vc-cli", "--quiet", "--"]


class OracleClient:
    """Line-buffered NDJSON client over ``vectorc serve-oracle``."""

    def __init__(self, root: Path | None = None, wall_ms: int | None = None) -> None:
        self.root = root or repo_root()
        cmd = [*find_vectorc_binary(self.root), "serve-oracle"]
        if wall_ms is not None:
            cmd.extend(["--wall-ms", str(wall_ms)])
        env = {**os.environ, "RUST_LOG": "warn"}
        self._proc = subprocess.Popen(
            cmd,
            cwd=self.root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

    def __enter__(self) -> "OracleClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._proc.poll() is None:
            if self._proc.stdin:
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass
            self._proc.wait(timeout=10)

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        line = json.dumps(payload, separators=(",", ":"))
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        resp_line = self._proc.stdout.readline()
        if not resp_line:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"vectorc serve-oracle closed unexpectedly: {stderr}")
        resp = json.loads(resp_line)
        if not resp.get("ok", False):
            raise RuntimeError(f"oracle error: {resp.get('error')}")
        return resp

    def vocab(self) -> dict[str, Any]:
        return self._request({"op": "vocab"})

    def eval_tokens_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not items:
            return []
        resp = self._request({"op": "eval_tokens_batch", "items": items})
        return resp["results"]

    def eval_ir(
        self,
        module: dict[str, Any],
        *,
        cases: list[dict[str, Any]] | None = None,
        inputs: list[list[int]] | None = None,
        fuel: int = 50_000,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"op": "eval_ir", "module": module, "fuel": fuel}
        if cases is not None:
            payload["cases"] = cases
        if inputs is not None:
            payload["inputs"] = inputs
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        resp_line = self._proc.stdout.readline()
        if not resp_line:
            raise RuntimeError("vectorc serve-oracle closed unexpectedly")
        return json.loads(resp_line)

    def canonicalize_tokens_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not items:
            return []
        resp = self._request({"op": "canonicalize_tokens_batch", "items": items})
        return resp["results"]

    def check_equiv(
        self,
        num_params: int,
        cand_tokens: list[int],
        spec_module: dict[str, Any],
        *,
        solver: str = "auto",
    ) -> dict[str, Any]:
        return self._request(
            {
                "op": "check_equiv",
                "num_params": num_params,
                "cand_tokens": cand_tokens,
                "spec_module": spec_module,
                "solver": solver,
            }
        )

    def eval_trace(
        self,
        module: dict[str, Any],
        inputs: list[list[int]],
    ) -> dict[str, Any]:
        return self._request(
            {
                "op": "eval_trace",
                "module": module,
                "inputs": inputs,
            }
        )
