"""Unit & live hardware tests for Era 3 (`v25` Engine Tap + `v27` SIMD `v128` / Metal GPU)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from vectorcompiler import (
    LatentSession,
    ManifoldClient,
    ManifoldError,
    MlxPrefillTap,
    SglangHiddenStateTap,
    VllmHiddenStateTap,
    run_metal_shader_mlx,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


class _FakeLayer:
    def __init__(self) -> None:
        self._fn: Any = None

    def register_forward_hook(self, fn: Any) -> Any:
        self._fn = fn

        class _Handle:
            def remove(_self) -> None:
                self._fn = None

        return _Handle()

    def run(self, inputs: tuple[Any, ...], output: Any) -> None:
        if self._fn is not None:
            self._fn(self, inputs, output)


class _FakeModel:
    def __init__(self, n_layers: int) -> None:
        self.model = type("_Inner", (), {"layers": [_FakeLayer() for _ in range(n_layers)]})()


class _FakeKvBackend:
    def __init__(self) -> None:
        self._layer_end = 4
        self.calls: list[int] = []

    def tokenize_prompt(self, prompt: str) -> list[int]:
        return [ord(ch) for ch in prompt]

    def extract_mid_with_kv(
        self,
        prompt: str,
        *,
        past_kv: list[tuple[Any, Any]] | None = None,
        prefix_token_ids: list[int] | None = None,
        prefix_h_end: Any | None = None,
    ) -> tuple[Any, list[tuple[Any, Any]], list[int], int]:
        ids = self.tokenize_prompt(prompt)
        p_len = 0
        if past_kv is not None and prefix_token_ids is not None and prefix_h_end is not None:
            limit = min(len(ids), len(prefix_token_ids), int(prefix_h_end.shape[0]))
            while p_len < limit and ids[p_len] == prefix_token_ids[p_len]:
                p_len += 1
        self.calls.append(p_len)
        arr = np.ones((len(ids), 8), dtype=np.float16)
        return arr, [(arr, arr)] * self._layer_end, ids, p_len


class TestEra3TapAndGpu(unittest.TestCase):
    def test_v25_latent_session_bf16_and_max_seq_256(self) -> None:
        with LatentSession() as ls:
            ping = ls.ping()
            self.assertTrue(ping["ok"])
            self.assertEqual(ping["max_seq_tokens"], 256)
            self.assertIn("bf16", ping["dtypes"])
            arr = np.ones((96, 64), dtype=np.float32) * 0.25
            try:
                resp = ls.synth(arr, dtype="bf16", param_types=["i32"], result_type="i32")
                self.assertIsInstance(resp, dict)
            except ManifoldError as exc:
                self.assertIn("latent resampler", str(exc).lower())
            bad = np.full((2, 64), np.inf, dtype=np.float32)
            with self.assertRaisesRegex(ManifoldError, "non-finite bf16"):
                ls.synth(bad, dtype="bf16", param_types=["i32"], result_type="i32")

    def test_v25_mlx_prefix_tap_and_vllm_sglang_hooks(self) -> None:
        fake = _FakeKvBackend()
        tap = MlxPrefillTap(fake, layer_split=4, dtype="bf16", max_tokens=64, max_entries=2)
        c0 = tap.tap_prompt("SYS: hello world; task A")
        c1 = tap.tap_prompt("SYS: hello world; task B")
        self.assertEqual(c0.cached_prefix_tokens, 0)
        self.assertGreater(c1.cached_prefix_tokens, 10)
        self.assertEqual(tap.prefix_hits, 1)
        self.assertEqual(tap.total_requests, 2)

        fm = _FakeModel(4)
        vllm_tap = VllmHiddenStateTap(layer_split=2, dtype="bf16", max_tokens=96).attach(fm)
        h = np.full((1, 8, 16), 1.0, dtype=np.float32)
        r = np.full((1, 8, 16), 0.5, dtype=np.float32)
        fm.model.layers[1].run((), (h, r))  # fused residual add -> 1.5
        fm.model.layers[1].run((), (h[:, :1, :], r[:, :1, :]))  # decode skip
        self.assertEqual(vllm_tap.prefill_captures, 1)
        self.assertEqual(vllm_tap.decode_skips, 1)
        cap = vllm_tap.pop_capture()
        assert cap is not None
        self.assertEqual(cap.shape, (8, 16))
        self.assertEqual(cap.dtype, "bf16")
        decoded = (np.frombuffer(cap.hidden_bytes, dtype="<u2").astype(np.uint32) << 16).view(
            np.float32
        )
        np.testing.assert_allclose(decoded, 1.5, atol=1e-3)
        vllm_tap.detach()

        sg_tap = SglangHiddenStateTap(layer_split=2, dtype="f16", max_tokens=96).attach(fm)
        ext_b = type("_B", (), {"forward_mode": type("_M", (), {"is_extend": lambda _s: True})()})()
        dec_b = type(
            "_B", (), {"forward_mode": type("_M", (), {"is_extend": lambda _s: False})()}
        )()
        fm.model.layers[1].run((ext_b,), h)
        fm.model.layers[1].run((dec_b,), h)
        self.assertEqual(sg_tap.prefill_captures, 1)
        self.assertEqual(sg_tap.decode_skips, 1)
        sg_tap.detach()

    def test_v27_emit_simd_gpu_and_live_metal_mlx(self) -> None:
        suite = json.loads(
            (REPO_ROOT / "benchmarks" / "simd_gpu_bench_v1" / "suite.json").read_text(
                encoding="utf-8"
            )
        )
        by_id = {str(k["id"]): k["ir"] for k in suite["kernels"]}
        with ManifoldClient() as mc:
            simd_res = mc.emit_simd(ir=by_id["f32_saxpy"], verify_simd=True)
            self.assertTrue(simd_res["ok"])
            self.assertTrue(simd_res["vectorized"])
            self.assertEqual(simd_res["lanes"], 4)

            wgsl_res = mc.emit_gpu(ir=by_id["f32_dot_product"], gpu_target="wgsl")
            self.assertIn("@compute @workgroup_size(64)", wgsl_res["shader_source"])

            try:
                import mlx.core as mx
            except ImportError:
                self.skipTest("mlx not installed")

            saxpy_art = mc.emit_gpu(ir=by_id["f32_saxpy"], gpu_target="metal")
            a = np.linspace(-2.0, 2.0, 256, dtype=np.float32)
            b = np.linspace(1.0, 3.0, 256, dtype=np.float32)
            out = run_metal_shader_mlx(
                saxpy_art,
                [mx.array(a), mx.array(b), mx.array([2.5], dtype=mx.float32)],
                length=256,
            )
            np.testing.assert_allclose(np.array(out), 2.5 * a + b, atol=1e-4)

            dot_art = mc.emit_gpu(ir=by_id["f32_dot_product"], gpu_target="metal")
            dot_out = run_metal_shader_mlx(
                dot_art,
                [mx.array(a), mx.array(b), mx.array([256], dtype=mx.uint32)],
                length=256,
            )
            np.testing.assert_allclose(np.array(dot_out)[0], float(np.dot(a, b)), atol=1e-3)

            xor_art = mc.emit_gpu(ir=by_id["i32_xor_mask"], gpu_target="metal")
            xs = np.arange(256, dtype=np.int32)
            xor_out = run_metal_shader_mlx(
                xor_art,
                [mx.array(xs), mx.array([0x5A5A], dtype=mx.int32)],
                length=256,
            )
            np.testing.assert_array_equal(np.array(xor_out), xs ^ np.int32(0x5A5A))


if __name__ == "__main__":
    unittest.main()
