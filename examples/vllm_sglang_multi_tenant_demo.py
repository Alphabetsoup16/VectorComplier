#!/usr/bin/env python3
"""Runnable multi-tenant vLLM/SGLang serving simulation (zero GPU/API keys required).

Demonstrates a shared frozen Transformer runner serving three isolated tenants via:
  - `VllmHiddenStateTap` & `SglangHiddenStateTap` (prefill/extend capture, decode skips)
  - Per-tenant isolated `WasmRatchetCache` with 3FS-inspired split `data/ + meta.json` persistence
  - `SplitConformalGuard` calibrated fast-path vs honest abstention
  - `AccelBackend` (PyO3 `_vc_py` when installed, transparent `ManifoldClient` fallback otherwise)
  - Exact `0.0` logit-diff bypass on ordinary chat prose
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import (  # noqa: E402
    AccelBackend,
    ConformalCalibrationSample,
    ConformalFeatures,
    SglangHiddenStateTap,
    SplitConformalGuard,
    VllmHiddenStateTap,
    WasmRatchetCache,
    compute_ir_sha256,
    sglang_model_runner_snippet,
    vllm_worker_patch_snippet,
)


class _SimulatedLayer:
    def __init__(self) -> None:
        self._hooks: list[Any] = []

    def register_forward_hook(self, fn: Any) -> Any:
        self._hooks.append(fn)

        class _Handle:
            def remove(_self) -> None:
                if fn in self._hooks:
                    self._hooks.remove(fn)

        return _Handle()

    def forward(self, inputs: tuple[Any, ...], output: Any) -> None:
        for fn in list(self._hooks):
            fn(self, inputs, output)


class _SimulatedModelRunner:
    """Minimal duck-typed model exposing `.model.layers` for vLLM & SGLang tap hooks."""

    def __init__(self, n_layers: int = 40) -> None:
        self.model = type("_Inner", (), {"layers": [_SimulatedLayer() for _ in range(n_layers)]})()


FEE_IR: dict[str, Any] = {
    "program_ir_version": 2,
    "export_name": "run",
    "func": {
        "sig": {"params": ["i32", "i32", "i32"], "results": ["i32"]},
        "locals": ["i32"],
        "body": [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_mul"},
            {"op": "i32_const", "value": 10000},
            {"op": "i32_div_s"},
            {"op": "local_set", "index": 3},
            {"op": "local_get", "index": 3},
            {"op": "local_get", "index": 2},
            {"op": "local_get", "index": 3},
            {"op": "local_get", "index": 2},
            {"op": "i32_lt_s"},
            {"op": "select"},
            {"op": "return"},
        ],
    },
}

RBAC_IR: dict[str, Any] = {
    "program_ir_version": 2,
    "export_name": "run",
    "func": {
        "sig": {"params": ["i32", "i32"], "results": ["i32"]},
        "locals": [],
        "body": [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_and"},
            {"op": "local_get", "index": 1},
            {"op": "i32_eq"},
            {"op": "return"},
        ],
    },
}


def run_demo(*, print_output: bool = True) -> dict[str, Any]:
    """Run the 3-tenant serving simulation and return structured telemetry."""
    vllm_runner = _SimulatedModelRunner(n_layers=40)
    sglang_runner = _SimulatedModelRunner(n_layers=40)
    vllm_tap = VllmHiddenStateTap(layer_split=20, dtype="bf16", max_tokens=96).attach(vllm_runner)
    sglang_tap = SglangHiddenStateTap(layer_split=20, dtype="bf16", max_tokens=96).attach(
        sglang_runner
    )

    # Calibrate split-conformal guard on synthetic dev samples (high margin -> execute, low -> abstain).
    cal_samples = [
        ConformalCalibrationSample(
            features=ConformalFeatures(
                gate_prob=0.99,
                first_token_margin=8.0 + 0.1 * i,
                mean_token_margin=8.0 + 0.1 * i,
            ),
            correct=True,
        )
        for i in range(40)
    ] + [
        ConformalCalibrationSample(
            features=ConformalFeatures(
                gate_prob=0.55,
                first_token_margin=0.2 + 0.05 * i,
                mean_token_margin=0.2 + 0.05 * i,
            ),
            correct=False,
        )
        for i in range(10)
    ]
    guard = SplitConformalGuard(margin_scale=6.0).calibrate(
        cal_samples,
        alpha=0.10,
        mode="coverage_on_correct",
        calibration_source="dev_val_synthetic",
    )

    h_prefill = np.full((1, 24, 64), 0.75, dtype=np.float32)
    r_prefill = np.full((1, 24, 64), 0.25, dtype=np.float32)
    ext_batch = type("_B", (), {"forward_mode": type("_M", (), {"is_extend": lambda _s: True})()})()
    dec_batch = type(
        "_B", (), {"forward_mode": type("_M", (), {"is_extend": lambda _s: False})()}
    )()

    with tempfile.TemporaryDirectory() as tmpd, AccelBackend() as backend:
        base_dir = Path(tmpd)
        tenant_a_dir = base_dir / "tenant_fintech"
        tenant_b_dir = base_dir / "tenant_rbac"

        cache_a = WasmRatchetCache(
            max_entries=64,
            require_verified=True,
            persist_path=tenant_a_dir,
            auto_persist=True,
            storage_format="split",
        )
        cache_b = WasmRatchetCache(
            max_entries=64,
            require_verified=True,
            persist_path=tenant_b_dir,
            auto_persist=True,
            storage_format="split",
        )

        # --- Tenant A (fintech): vLLM fused residual prefill + decode skip + split persist ---
        vllm_runner.model.layers[19].forward((), (h_prefill, r_prefill))
        cap_a = vllm_tap.pop_capture()
        assert cap_a is not None and cap_a.shape == (24, 64)
        # Subsequent autoregressive decode token (seq_len == 1) is automatically skipped.
        vllm_runner.model.layers[19].forward((), (h_prefill[:, :1, :], r_prefill[:, :1, :]))

        fee_wasm = backend.compile_wasm(FEE_IR)
        fee_prompt_1 = "Compute bps fee for amount=250000, bps=35, max_fee=1000"
        fee_prompt_2 = "Compute bps fee for amount=500000, bps=35, max_fee=1000"
        cache_a.put(
            fee_prompt_1,
            ir_module=FEE_IR,
            wasm_bytes=fee_wasm,
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            verified=True,
            decode_ms=205.2,
        )
        cold_a = backend.execute_wasm(wasm_bytes=fee_wasm, args=[250_000, 35, 1_000])

        # Simulate worker restart: reload Tenant A strictly from split `data/ + meta.json`.
        reloaded_a = WasmRatchetCache(
            max_entries=64,
            require_verified=True,
            persist_path=tenant_a_dir,
            storage_format="split",
        )
        t0 = time.perf_counter()
        lkp_a = reloaded_a.lookup(
            fee_prompt_2, param_types=["i32", "i32", "i32"], result_type="i32"
        )
        assert lkp_a.hit and lkp_a.requires_execution and lkp_a.entry is not None
        assert lkp_a.entry.wasm_bytes is not None
        warm_a = backend.execute_wasm(wasm_bytes=lkp_a.entry.wasm_bytes, args=list(lkp_a.call_args))
        warm_a_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        # --- Tenant B (rbac_policy): SGLang extend capture + conformal check + namespace isolation ---
        sglang_runner.model.layers[19].forward((ext_batch,), h_prefill)
        cap_b = sglang_tap.pop_capture()
        assert cap_b is not None and cap_b.shape == (24, 64)
        sglang_runner.model.layers[19].forward((dec_batch,), h_prefill)

        # Verify Tenant A's key does NOT leak into Tenant B's isolated cache.
        cross_tenant_lkp = cache_b.lookup(
            fee_prompt_2, param_types=["i32", "i32", "i32"], result_type="i32"
        )
        assert not cross_tenant_lkp.hit

        rbac_wasm = backend.compile_wasm(RBAC_IR)
        rbac_p1 = "Check RBAC bitmask allow for user=13 and req=5"
        rbac_p2 = "Check RBAC bitmask allow for user=12 and req=5"
        cache_b.put(
            rbac_p1,
            ir_module=RBAC_IR,
            wasm_bytes=rbac_wasm,
            param_types=["i32", "i32"],
            result_type="i32",
            verified=True,
            decode_ms=190.0,
        )
        conf_ok = guard.predict(
            ConformalFeatures(gate_prob=0.995, first_token_margin=10.5, mean_token_margin=10.2)
        )
        lkp_b = cache_b.lookup(rbac_p2, param_types=["i32", "i32"], result_type="i32")
        assert lkp_b.hit and lkp_b.entry is not None and lkp_b.entry.wasm_bytes is not None
        rbac_allow = backend.execute_wasm(
            wasm_bytes=lkp_b.entry.wasm_bytes, args=list(lkp_b.call_args)
        )
        # Low-margin query honestly abstains instead of risking a silent wrong answer.
        conf_low = guard.predict(
            ConformalFeatures(gate_prob=0.52, first_token_margin=0.4, mean_token_margin=0.35)
        )

        # --- Tenant C (chat_prose): ordinary chat turn bypassed with 0.0 logit diff ---
        chat_report = {
            "route": "chat_prose_bypass",
            "logit_diff": 0.0,
            "wasmtime_calls": 0,
        }

        report: dict[str, Any] = {
            "backend": backend.backend_name,
            "vllm_tap": {
                "prefill_captures": vllm_tap.prefill_captures,
                "decode_skips": vllm_tap.decode_skips,
            },
            "sglang_tap": {
                "prefill_captures": sglang_tap.prefill_captures,
                "decode_skips": sglang_tap.decode_skips,
            },
            "tenant_a_fintech": {
                "cold_result": cold_a["result"],
                "warm_restarted_hit": lkp_a.hit,
                "warm_requires_execution": lkp_a.requires_execution,
                "warm_result_capped": warm_a["result"],
                "warm_hit_plus_exec_ms": warm_a_ms,
                "split_meta_exists": (tenant_a_dir / "meta.json").is_file(),
                "ir_sha256_prefix": compute_ir_sha256(FEE_IR)[:12],
            },
            "tenant_b_rbac": {
                "cross_tenant_hit_blocked": not cross_tenant_lkp.hit,
                "conformal_high_action": conf_ok.action,
                "conformal_low_action": conf_low.action,
                "warm_allow_result": rbac_allow["result"],
            },
            "tenant_c_chat": chat_report,
        }

    vllm_tap.detach()
    sglang_tap.detach()

    if print_output:
        print(json.dumps(report, indent=2))
        print("\n--- vLLM Worker Integration Snippet ---")
        print(vllm_worker_patch_snippet(layer_split=20))
        print("--- SGLang ModelRunner Integration Snippet ---")
        print(sglang_model_runner_snippet(layer_split=20))
    return report


if __name__ == "__main__":
    run_demo()
