"""Fast contract tests pinning the MLX / Apple Silicon Metal APIs used by VectorCompiler.

Runs completely offline in < 1s and fails loudly if an upstream MLX release changes
`mx.load(..., return_metadata=True)`, quantized matmul dtype preservation, fused GQA
causal SDPA, `mx.fast.rms_norm` / `nn.RoPE` under `mx.compile(..., shapeless=True)`,
or zero-copy `np.array(..., copy=False)`.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

try:
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    HAS_MLX = True
except ImportError:  # pragma: no cover - non-Apple-Silicon CI fallback
    HAS_MLX = False


@unittest.skipUnless(HAS_MLX, "mlx is not installed")
class MlxAssumptionsTest(unittest.TestCase):
    def test_load_return_metadata_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            path = Path(tmpd) / "meta_probe.safetensors"
            arr = mx.arange(6, dtype=mx.float16).reshape(2, 3)
            mx.save_safetensors(
                str(path),
                {"w": arr},
                metadata={"arch": "qwen25_mid_lora_v1", "layer_start": "10", "layer_end": "14"},
            )
            loaded = mx.load(str(path), return_metadata=True)
            self.assertIsInstance(loaded, tuple)
            assert isinstance(loaded, tuple)
            tensors, meta = loaded
            self.assertIn("w", tensors)
            self.assertIsInstance(meta, dict)
            self.assertEqual(meta["arch"], "qwen25_mid_lora_v1")
            self.assertEqual(meta["layer_start"], "10")
            self.assertEqual(meta["layer_end"], "14")

    def test_quantized_matmul_preserves_f16_and_bf16_dtypes(self) -> None:
        mx.random.seed(11)
        rows, cols = 128, 128
        for dtype in (mx.float16, mx.bfloat16):
            w = (mx.random.normal((rows, cols)) * 0.02).astype(dtype)
            x = (mx.random.normal((1, 5, cols)) * 0.1).astype(dtype)
            qw, qs, qb = mx.quantize(w, group_size=64, bits=4)

            y_q = mx.quantized_matmul(x, qw, qs, qb, transpose=True, group_size=64, bits=4)
            w_deq = mx.dequantize(qw, qs, qb, group_size=64, bits=4)
            y_dense = x @ w_deq.T
            mx.eval(y_q, w_deq, y_dense)

            self.assertEqual(y_q.dtype, dtype)
            self.assertEqual(w_deq.dtype, dtype)
            max_diff = float(
                mx.max(mx.abs(y_q.astype(mx.float32) - y_dense.astype(mx.float32))).item()
            )
            self.assertLess(max_diff, 5e-2)

    def test_fused_gqa_causal_sdpa_matches_explicit_7b_geometry(self) -> None:
        # Mirrors Qwen2.5-Coder-7B GQA geometry (28 Q heads, 4 KV heads, head_dim=128).
        mx.random.seed(23)
        b, n_q, n_kv, t, hd = 1, 28, 4, 12, 128
        q = (mx.random.normal((b, n_q, t, hd)) * 0.1).astype(mx.float16)
        k = (mx.random.normal((b, n_kv, t, hd)) * 0.1).astype(mx.float16)
        v = (mx.random.normal((b, n_kv, t, hd)) * 0.1).astype(mx.float16)
        scale = 1.0 / math.sqrt(float(hd))

        fused = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")

        rep = n_q // n_kv
        k_rep = mx.repeat(k, rep, axis=1).astype(mx.float32)
        v_rep = mx.repeat(v, rep, axis=1).astype(mx.float32)
        causal = mx.triu(mx.full((t, t), -1e9, dtype=mx.float32), k=1)[None, None, :, :]
        scores = (q.astype(mx.float32) @ k_rep.transpose(0, 1, 3, 2)) * scale + causal
        ref = (mx.softmax(scores, axis=-1) @ v_rep).astype(mx.float16)
        mx.eval(fused, ref)

        self.assertEqual(fused.dtype, mx.float16)
        diff = float(mx.max(mx.abs(fused.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLess(diff, 2e-3)

    def test_shapeless_compile_rmsnorm_rope_variable_lengths(self) -> None:
        mx.random.seed(37)
        # Mirrors Qwen head_dim >= 64 (128 in 7B/1.5B, 64 in 0.5B) required for shapeless causal SDPA.
        d_model, n_q, n_kv, hd = 256, 4, 2, 64
        w_emb = (mx.random.normal((64, d_model)) * 0.02).astype(mx.bfloat16)
        qw, qs, qb = mx.quantize(w_emb, group_size=64, bits=4)
        rms_w = mx.ones((d_model,), dtype=mx.bfloat16)
        q_w, q_s, q_b = mx.quantize(
            (mx.random.normal((d_model, d_model)) * 0.02).astype(mx.bfloat16),
            group_size=64,
            bits=4,
        )
        kv_w, kv_s, kv_b = mx.quantize(
            (mx.random.normal((n_kv * hd, d_model)) * 0.02).astype(mx.bfloat16),
            group_size=64,
            bits=4,
        )
        rope = nn.RoPE(hd, traditional=False, base=1_000_000.0)
        scale = 1.0 / math.sqrt(float(hd))
        mx.eval(qw, qs, qb, rms_w, q_w, q_s, q_b, kv_w, kv_s, kv_b)

        def _forward(tok_ids: mx.array) -> mx.array:
            h = mx.dequantize(qw[tok_ids], qs[tok_ids], qb[tok_ids], group_size=64, bits=4).astype(
                mx.bfloat16
            )
            hn = mx.fast.rms_norm(h, rms_w, 1e-6)
            q = mx.unflatten(
                mx.quantized_matmul(hn, q_w, q_s, q_b, transpose=True, group_size=64, bits=4),
                -1,
                (n_q, hd),
            ).transpose(0, 2, 1, 3)
            k = mx.unflatten(
                mx.quantized_matmul(hn, kv_w, kv_s, kv_b, transpose=True, group_size=64, bits=4),
                -1,
                (n_kv, hd),
            ).transpose(0, 2, 1, 3)
            v = mx.unflatten(
                mx.quantized_matmul(hn, kv_w, kv_s, kv_b, transpose=True, group_size=64, bits=4),
                -1,
                (n_kv, hd),
            ).transpose(0, 2, 1, 3)
            att = mx.fast.scaled_dot_product_attention(
                rope(q), rope(k), v, scale=scale, mask="causal"
            )
            return h + mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)

        compiled = mx.compile(_forward, shapeless=True)
        for seq_len in (1, 5, 17, 32):
            ids = mx.arange(seq_len, dtype=mx.int32)[None, :] % 64
            y_c = compiled(ids)
            y_e = _forward(ids)
            mx.eval(y_c, y_e)
            self.assertEqual(y_c.dtype, mx.bfloat16)
            self.assertEqual(y_c.shape, (1, seq_len, d_model))
            diff = float(mx.max(mx.abs(y_c.astype(mx.float32) - y_e.astype(mx.float32))).item())
            self.assertLess(diff, 1e-3)

    def test_zero_copy_numpy_f16_contiguity(self) -> None:
        arr_mx = mx.arange(24, dtype=mx.float16).reshape(3, 8)
        mx.eval(arr_mx)
        arr_np = np.array(arr_mx, copy=False)
        self.assertEqual(arr_np.dtype, np.float16)
        self.assertTrue(arr_np.flags["C_CONTIGUOUS"])
        self.assertEqual(arr_np.tolist(), arr_mx.tolist())


if __name__ == "__main__":
    unittest.main()
