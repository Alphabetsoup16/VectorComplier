#!/usr/bin/env python3
"""Constrained LLM Logit-Masking Bridge (`manifold mask-server` + MLX logit masking).

Demonstrates Pillar 3 (Workstream 7a):
1. Persistent `MaskOracleClient` driving `target/release/manifold mask-server` over stdio NDJSON.
2. Exact token-level grammar/stack/type/branch/memory masking for:
   - `i32_core` (with linked host imports like `std.bits::popcnt`)
   - `typed_wasm` (bounded loops `loop`/`br`/`br_if`, `i64` ops, bounded linear memory)
3. Benchmark comparing unconstrained LLM-style logit sampling vs `manifold` constrained
   logit masking on 100% static IR validity & Wasmtime sandbox compilation rate.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def find_manifold_binary(root: Path | None = None) -> list[str]:
    env_bin = os.environ.get("MANIFOLD_BIN")
    if env_bin:
        return [env_bin]
    r = root or repo_root()
    rel = r / "target" / "release" / "manifold"
    if rel.is_file():
        return [str(rel)]
    dbg = r / "target" / "debug" / "manifold"
    if dbg.is_file():
        return [str(dbg)]
    return ["cargo", "run", "--locked", "-p", "vc-manifold", "--quiet", "--"]


class MaskOracleClient:
    """Line-buffered NDJSON client over `manifold mask-server` for per-token logit masking."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or repo_root()
        cmd = [*find_manifold_binary(self.root), "mask-server"]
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

    def __enter__(self) -> MaskOracleClient:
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

    def _req(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"manifold mask-server exited unexpectedly: {stderr}")
        resp = json.loads(line)
        if not resp.get("ok", False):
            raise RuntimeError(f"mask-server error: {resp.get('error')}")
        return resp

    def vocab(
        self,
        *,
        mode: str = "i32_core",
        num_params: int = 2,
        num_locals: int = 0,
        allow_memory: bool = False,
        max_body_tokens: int = 16,
        max_control_depth: int = 2,
    ) -> dict[str, Any]:
        return self._req(
            {
                "op": "vocab",
                "mode": mode,
                "num_params": num_params,
                "num_locals": num_locals,
                "allow_memory": allow_memory,
                "max_body_tokens": max_body_tokens,
                "max_control_depth": max_control_depth,
            }
        )

    def mask_step(
        self,
        prefix_tokens: list[int],
        *,
        mode: str = "i32_core",
        num_params: int = 2,
        num_locals: int = 0,
        allow_memory: bool = False,
        max_body_tokens: int = 16,
        max_control_depth: int = 2,
        imports: list[dict[str, Any]] | None = None,
        decode: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "mask",
            "mode": mode,
            "num_params": num_params,
            "num_locals": num_locals,
            "allow_memory": allow_memory,
            "max_body_tokens": max_body_tokens,
            "max_control_depth": max_control_depth,
            "prefix_tokens": prefix_tokens,
            "decode": decode,
        }
        if imports:
            payload["imports"] = imports
        return self._req(payload)


def sample_constrained_logits(
    mask_client: MaskOracleClient,
    rng: np.random.Generator,
    *,
    mode: str,
    num_params: int,
    num_locals: int = 0,
    allow_memory: bool = False,
    max_body_tokens: int = 14,
    imports: list[dict[str, Any]] | None = None,
) -> tuple[list[int], dict[str, Any] | None]:
    """Simulate an LLM autoregressive decoder sampling with `manifold` logit masking (-inf invalid tokens)."""
    prefix: list[int] = []
    mod = None
    for _step in range(max_body_tokens + 4):
        state = mask_client.mask_step(
            prefix,
            mode=mode,
            num_params=num_params,
            num_locals=num_locals,
            allow_memory=allow_memory,
            max_body_tokens=max_body_tokens,
            imports=imports,
            decode=True,
        )
        if state["finished"]:
            mod = state.get("module")
            break
        mask = np.asarray(state["mask"], dtype=bool)
        logits = rng.normal(0.0, 2.0, size=mask.shape[0]).astype(np.float64)
        logits[~mask] = -1e9
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        tok = int(rng.choice(mask.shape[0], p=probs))
        prefix.append(tok)
    return prefix, mod


def sample_unconstrained_logits(
    rng: np.random.Generator,
    vocab_size: int,
    ret_id: int,
    *,
    max_body_tokens: int = 14,
) -> list[int]:
    """Unconstrained autoregressive baseline (draws from full logit vector without grammar mask)."""
    toks: list[int] = []
    for _ in range(max_body_tokens):
        logits = rng.normal(0.0, 2.0, size=vocab_size).astype(np.float64)
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        tok = int(rng.choice(vocab_size, p=probs))
        toks.append(tok)
        if tok == ret_id:
            break
    return toks


def run_benchmark(trials_per_suite: int = 60, seed: int = 2026) -> dict[str, Any]:
    from oracle_client import OracleClient

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    results: dict[str, Any] = {}

    with MaskOracleClient() as mc, OracleClient() as oc:
        # Suite A: i32_core + linked host import (std.bits::popcnt)
        v_core = mc.vocab(mode="i32_core", num_params=2)
        core_ret_id = v_core["vocab"].index("return")
        imports_core = [{"module": "std.bits", "name": "popcnt", "params": 1}]
        core_vocab_size = int(v_core["vocab_size"]) + len(imports_core)

        unc_valid_core = 0
        for _ in range(trials_per_suite):
            raw_toks = sample_unconstrained_logits(
                rng, core_vocab_size, core_ret_id, max_body_tokens=12
            )
            # Test via single vectorc token evaluator (only base tokens; any out-of-mask fails)
            if any(t >= int(v_core["vocab_size"]) for t in raw_toks):
                continue
            r = oc.eval_tokens_batch([{"num_params": 2, "tokens": raw_toks, "inputs": [[3, 5]]}])[0]
            if r["validate_ok"] and r["compile_ok"]:
                unc_valid_core += 1

        con_valid_core = 0
        con_linked_used = 0
        for _ in range(trials_per_suite):
            _toks, mod = sample_constrained_logits(
                mc,
                rng,
                mode="i32_core",
                num_params=2,
                max_body_tokens=12,
                imports=imports_core,
            )
            if mod is not None:
                if any(ins.get("op") == "call_import" for ins in mod["func"]["body"]):
                    con_linked_used += 1
                con_valid_core += 1

        # Suite B: typed_wasm (loops, i64, bounded linear memory)
        v_typed = mc.vocab(
            mode="typed_wasm",
            num_params=2,
            num_locals=1,
            allow_memory=True,
            max_body_tokens=14,
            max_control_depth=2,
        )
        typed_ret_id = v_typed["vocab"].index("return")
        typed_vocab_size = int(v_typed["vocab_size"])

        unc_valid_typed = 0
        for _ in range(trials_per_suite):
            raw_toks = sample_unconstrained_logits(
                rng, typed_vocab_size, typed_ret_id, max_body_tokens=14
            )
            try:
                st = mc.mask_step(
                    raw_toks,
                    mode="typed_wasm",
                    num_params=2,
                    num_locals=1,
                    allow_memory=True,
                    max_body_tokens=14,
                    max_control_depth=2,
                    decode=True,
                )
                if st.get("module") is not None:
                    unc_valid_typed += 1
            except RuntimeError:
                pass

        # Also compile every generated typed_wasm module through real Wasmtime via persistent `manifold mcp`
        manifold_proc = subprocess.Popen(
            [*find_manifold_binary(), "mcp"],
            cwd=repo_root(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env={**os.environ, "RUST_LOG": "warn"},
        )
        assert manifold_proc.stdin is not None and manifold_proc.stdout is not None
        manifold_proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "llm_constrained", "version": "0.1"},
                    },
                }
            )
            + "\n"
        )
        manifold_proc.stdin.flush()
        manifold_proc.stdout.readline()

        con_valid_typed = 0
        con_compile_typed = 0
        con_loop_or_mem = 0
        rpc_id = 2
        for _ in range(trials_per_suite):
            _toks, mod = sample_constrained_logits(
                mc,
                rng,
                mode="typed_wasm",
                num_params=2,
                num_locals=1,
                allow_memory=True,
                max_body_tokens=14,
            )
            if mod is not None:
                con_valid_typed += 1
                body_ops = {ins.get("op") for ins in mod["func"]["body"]}
                if body_ops & {"loop", "i32_load", "i32_store", "i64_add", "i64_extend_i32_s"}:
                    con_loop_or_mem += 1
                call_args: dict[str, Any] = {
                    "ir": mod,
                    "args": [3, 5],
                    "fuel": 500,
                }
                if mod.get("memory_pages") is not None:
                    call_args["memory_hex"] = "00" * 64
                manifold_proc.stdin.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": rpc_id,
                            "method": "tools/call",
                            "params": {"name": "manifold_run", "arguments": call_args},
                        }
                    )
                    + "\n"
                )
                manifold_proc.stdin.flush()
                rpc_id += 1
                mresp = json.loads(manifold_proc.stdout.readline())
                if not mresp["result"].get("isError", True):
                    con_compile_typed += 1
                else:
                    # Runtime traps (fuel exhaustion, OOB memory load, float->int NaN) mean Wasmtime compilation + policy passed!
                    txt = mresp["result"]["content"][0]["text"]
                    if (
                        "lower failed" not in txt
                        and "Wasm compile/policy failed" not in txt
                        and "parse" not in txt.lower()
                    ):
                        con_compile_typed += 1

        manifold_proc.stdin.close()
        manifold_proc.wait(timeout=10)

        results = {
            "trials_per_suite": trials_per_suite,
            "i32_core_with_imports": {
                "vocab_size_with_imports": core_vocab_size,
                "unconstrained_valid_rate": round(unc_valid_core / trials_per_suite, 4),
                "constrained_valid_rate": round(con_valid_core / trials_per_suite, 4),
                "rollouts_using_call_import": con_linked_used,
            },
            "typed_wasm_loops_i64_memory": {
                "vocab_size": typed_vocab_size,
                "unconstrained_valid_rate": round(unc_valid_typed / trials_per_suite, 4),
                "constrained_valid_rate": round(con_valid_typed / trials_per_suite, 4),
                "constrained_wasm_compile_rate": round(con_compile_typed / trials_per_suite, 4),
                "rollouts_with_loop_i64_or_mem": con_loop_or_mem,
            },
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
    return results


def main() -> None:
    rep = run_benchmark()
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
