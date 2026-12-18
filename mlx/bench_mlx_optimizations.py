#!/usr/bin/env python3
"""Live Apple Silicon MLX + Rust `manifold` optimization benchmark & parity verifier.

Measures end-to-end speedups, memory reductions, and numerical parity across:
  1. Selective half-model `mmap` Safetensors load + row-only quantized embedding dequantization
     vs. full `mx.load` + eager full-vocab `151,936 x 1536` dequantization.
  2. Compiled shapeless 14-layer `MlxQwenResidualBackend` (`mask="causal"`, `unflatten`/`flatten`,
     zero-copy `np.array(..., copy=False)`) vs. eager 14-layer explicit-mask + `.tolist()`.
  3. Real `direct_latent_decoder_v1.safetensors` through `target/release/manifold` (`LatentSession`)
     on `benchmarks/fixtures/direct_latent_decoder_parity_v1.json`, plus MLX `DirectLatentWasmDecoderMLX`
     CPU/GPU & batched parity after switching `_mha` to `mx.fast.scaled_dot_product_attention`.
  4. Stage B compiled vectorized soft-token injection (`_inject_h8_batch_vec`) + fused GQA SDPA +
     `mx.async_eval` vs. legacy uncompiled `_inject_h8_batch` + `mx.repeat` GQA (`B=32, d=1536`).
  5. Packed `.safetensors` sequence cache vs. legacy multi-key `.npz` (2,000 sequences).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from model import _flatten_params  # noqa: E402
from train_direct_decoder import (  # noqa: E402
    DirectLatentWasmDecoderMLX,
    _load_direct_weights_cpu,
    _verify_batched_parity,
)
from train_in_latent_feedback import (  # noqa: E402
    FEEDBACK_D_HID,
    FEEDBACK_NUM_TOKENS,
    LatentFeedbackProjectorMLX,
    _inject_h8_batch,
    _inject_h8_batch_vec,
    _pack_h10_injection_batch,
)
from train_latent_channel import QwenMidLoraBlocks  # noqa: E402
from train_typed_v2 import TYPED_BOS_ID  # noqa: E402
from vc_mlx import (  # noqa: E402
    Z_DIM,
    load_packed_sequence_cache,
    save_packed_sequence_cache,
    write_clean_json,
)
from vectorcompiler import LatentSession, MlxQwenResidualBackend  # noqa: E402

CACHE_MODELS_DIR = Path.home() / ".cache" / "vectorcompiler" / "models"


def _legacy_mha_gqa_lora(
    h_in: mx.array,
    kv_mask: mx.array | None,
    lora: QwenMidLoraBlocks,
    weights: dict[str, mx.array],
    rope: nn.RoPE,
) -> mx.array:
    """Exact pre-optimization `QwenMidLoraBlocks.__call__` (manual `mx.repeat` GQA)."""
    b, t, _ = h_in.shape
    causal = mx.triu(mx.full((t, t), -60000.0, dtype=mx.float32), k=1)[None, None, :, :]
    mask_4d = causal if kv_mask is None else causal + (1.0 - kv_mask)[:, None, None, :] * -60000.0
    h = h_in.astype(mx.float32)
    rep = lora.n_heads // lora.n_kv_heads

    for idx, li in enumerate(range(lora.layer_start, lora.layer_end)):
        lp = f"model.layers.{li}"
        lor = lora.layer_adapters[idx]
        h_norm = mx.fast.rms_norm(
            h, weights[f"{lp}.input_layernorm.weight"].astype(mx.float32), lora.rms_eps
        )
        q = lora._qlinear_frozen(
            h_norm, weights, f"{lp}.self_attn.q_proj", with_bias=True
        ) + lor.q_proj(h_norm)
        k = lora._qlinear_frozen(h_norm, weights, f"{lp}.self_attn.k_proj", with_bias=True)
        v = lora._qlinear_frozen(
            h_norm, weights, f"{lp}.self_attn.v_proj", with_bias=True
        ) + lor.v_proj(h_norm)

        q = q.reshape(b, t, lora.n_heads, lora.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, lora.n_kv_heads, lora.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, lora.n_kv_heads, lora.head_dim).transpose(0, 2, 1, 3)
        q = rope(q)
        k = rope(k)
        k_rep = mx.repeat(k, rep, axis=1)
        v_rep = mx.repeat(v, rep, axis=1)
        scores = (q @ k_rep.transpose(0, 1, 3, 2)) * lora.scale + mask_4d
        attn_out = mx.softmax(scores, axis=-1) @ v_rep
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(b, t, lora.d_model)
        h = (
            h
            + lora._qlinear_frozen(attn_out, weights, f"{lp}.self_attn.o_proj", with_bias=False)
            + lor.o_proj(attn_out)
        )

        m_norm = mx.fast.rms_norm(
            h, weights[f"{lp}.post_attention_layernorm.weight"].astype(mx.float32), lora.rms_eps
        )
        gate = nn.silu(
            lora._qlinear_frozen(m_norm, weights, f"{lp}.mlp.gate_proj", with_bias=False)
        )
        up = lora._qlinear_frozen(m_norm, weights, f"{lp}.mlp.up_proj", with_bias=False)
        h = h + lora._qlinear_frozen(gate * up, weights, f"{lp}.mlp.down_proj", with_bias=False)
    return h


def _build_qwen15b_synthetic_model(model_dir: Path) -> None:
    """Create a realistic 28-layer, d=1536, 151,936-vocab 4-bit Qwen2.5-Coder-1.5B checkpoint."""
    vocab_size = 151_936
    d_model = 1536
    n_layers = 28
    n_heads = 12
    n_kv_heads = 2
    kv_dim = n_kv_heads * (d_model // n_heads)  # 256
    inter = 8960

    mx.random.seed(7001)

    def _quant(rows: int, cols: int) -> tuple[mx.array, mx.array, mx.array]:
        w = mx.random.normal((rows, cols)).astype(mx.float16) * 0.02
        return mx.quantize(w, group_size=64, bits=4)

    ew, es, eb = _quant(vocab_size, d_model)
    norm_t = mx.ones((d_model,), dtype=mx.float16)
    zero_d = mx.zeros((d_model,), dtype=mx.float16)
    zero_kv = mx.zeros((kv_dim,), dtype=mx.float16)

    # Re-use 2 distinct layer prototypes to generate full 28-layer 1.5B geometry in <2s.
    protos: list[dict[str, mx.array]] = []
    for _ in range(2):
        proto: dict[str, mx.array] = {}
        for proj, (r, c, has_b) in (
            ("self_attn.q_proj", (d_model, d_model, True)),
            ("self_attn.k_proj", (kv_dim, d_model, True)),
            ("self_attn.v_proj", (kv_dim, d_model, True)),
            ("self_attn.o_proj", (d_model, d_model, False)),
            ("mlp.gate_proj", (inter, d_model, False)),
            ("mlp.up_proj", (inter, d_model, False)),
            ("mlp.down_proj", (d_model, inter, False)),
        ):
            qw, qs, qb = _quant(r, c)
            proto[f"{proj}.weight"] = qw
            proto[f"{proj}.scales"] = qs
            proto[f"{proj}.biases"] = qb
            if has_b:
                proto[f"{proj}.bias"] = zero_d if r == d_model else zero_kv
        protos.append(proto)

    tensors: dict[str, mx.array] = {
        "model.embed_tokens.weight": ew,
        "model.embed_tokens.scales": es,
        "model.embed_tokens.biases": eb,
        "model.norm.weight": norm_t,
    }
    for li in range(n_layers):
        lp = f"model.layers.{li}"
        p = protos[li % len(protos)]
        tensors[f"{lp}.input_layernorm.weight"] = norm_t
        tensors[f"{lp}.post_attention_layernorm.weight"] = norm_t
        for k, v in p.items():
            tensors[f"{lp}.{k}"] = v

    mx.eval(*tensors.values())
    mx.save_safetensors(str(model_dir / "model.safetensors"), tensors)

    cfg = {
        "hidden_size": d_model,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "quantization": {"group_size": 64, "bits": 4},
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    base_toks = [chr(ord("a") + i) for i in range(26)] + [chr(ord("A") + i) for i in range(26)]
    base_toks += [str(i) for i in range(10)] + [
        " ",
        "!",
        "\n",
        "(",
        ")",
        ",",
        ".",
        ":",
        "_",
        "-",
        "+",
    ]
    vocab = {tok: i for i, tok in enumerate(base_toks)}
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": vocab, "merges": []}}),
        encoding="utf-8",
    )


def _eager_legacy_runtime_extract(
    weights: dict[str, mx.array],
    embed_full: mx.array,
    ids: list[int],
    rope: nn.RoPE,
    *,
    layer_end: int = 14,
) -> np.ndarray:
    t = len(ids)
    causal = mx.triu(mx.full((t, t), -60000.0, dtype=mx.float16), k=1)[None, None, :, :]
    h = embed_full[mx.array([ids], dtype=mx.int32)]

    def _ql(x: mx.array, prefix: str, *, with_bias: bool) -> mx.array:
        y = mx.quantized_matmul(
            x,
            weights[f"{prefix}.weight"],
            weights[f"{prefix}.scales"],
            weights[f"{prefix}.biases"],
            transpose=True,
            group_size=64,
            bits=4,
        )
        if with_bias and f"{prefix}.bias" in weights:
            y = y + weights[f"{prefix}.bias"]
        return y

    for li in range(layer_end):
        lp = f"model.layers.{li}"
        hn = mx.fast.rms_norm(h, weights[f"{lp}.input_layernorm.weight"], 1e-6)
        q = (
            _ql(hn, f"{lp}.self_attn.q_proj", with_bias=True)
            .reshape(1, t, 12, 128)
            .transpose(0, 2, 1, 3)
        )
        k = (
            _ql(hn, f"{lp}.self_attn.k_proj", with_bias=True)
            .reshape(1, t, 2, 128)
            .transpose(0, 2, 1, 3)
        )
        v = (
            _ql(hn, f"{lp}.self_attn.v_proj", with_bias=True)
            .reshape(1, t, 2, 128)
            .transpose(0, 2, 1, 3)
        )
        q = rope(q)
        k = rope(k)
        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / (128.0**0.5), mask=causal)
        att = att.transpose(0, 2, 1, 3).reshape(1, t, 1536)
        h = h + _ql(att, f"{lp}.self_attn.o_proj", with_bias=False)

        mn = mx.fast.rms_norm(h, weights[f"{lp}.post_attention_layernorm.weight"], 1e-6)
        gate = nn.silu(_ql(mn, f"{lp}.mlp.gate_proj", with_bias=False))
        up = _ql(mn, f"{lp}.mlp.up_proj", with_bias=False)
        h = h + _ql(gate * up, f"{lp}.mlp.down_proj", with_bias=False)
    mx.eval(h)
    return np.asarray(h[0].tolist(), dtype=np.float16)


class _DummyExt:
    """Lightweight extractor shim wrapping selective 1.5B weights for Stage B benchmark."""

    def __init__(self, model_dir: Path, weights: dict[str, mx.array]) -> None:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        qcfg = cfg.get("quantization", {"group_size": 64, "bits": 4})
        self.group_size = int(qcfg.get("group_size", 64))
        self.bits = int(qcfg.get("bits", 4))
        self.d_model = int(cfg["hidden_size"])
        self.n_layers = int(cfg["num_hidden_layers"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = self.d_model // self.n_heads
        self.rms_eps = float(cfg["rms_norm_eps"])
        self.scale = 1.0 / (float(self.head_dim) ** 0.5)
        self.weights = weights
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=float(cfg["rope_theta"]))


def run_benchmark(binary: Path) -> dict[str, Any]:
    results: dict[str, Any] = {
        "schema_version": 1,
        "arch": "mlx_optimizations_v610",
        "mlx_version": mx.__version__,
        "device": str(mx.default_device()),
    }

    with tempfile.TemporaryDirectory() as tmpd_str:
        tmpd = Path(tmpd_str)
        model_dir = tmpd / "qwen15b_synth_4bit"
        model_dir.mkdir(parents=True, exist_ok=True)
        print("1. Building exact Qwen2.5-1.5B-4bit geometry checkpoint in TemporaryDirectory...")
        _build_qwen15b_synthetic_model(model_dir)
        model_bytes = (model_dir / "model.safetensors").stat().st_size

        # ------------------------------------------------------------------
        # Benchmark 1: Full mx.load + eager embed dequant + 1st prompt vs selective + row-only
        # ------------------------------------------------------------------
        print("2. Benchmarking selective half-model load + row-only embedding dequant...")
        mx.clear_cache()
        mx.reset_peak_memory()
        base_active_0 = mx.get_active_memory()
        t0 = time.perf_counter()
        full_raw = mx.load(str(model_dir / "model.safetensors"))
        full_w = full_raw[0] if isinstance(full_raw, tuple) else full_raw
        full_emb = mx.dequantize(
            full_w["model.embed_tokens.weight"],
            full_w["model.embed_tokens.scales"],
            full_w["model.embed_tokens.biases"],
            group_size=64,
            bits=4,
        ).astype(mx.float16)
        mx.eval(full_w, full_emb)
        legacy_load_ms = (time.perf_counter() - t0) * 1000.0
        legacy_active_mb = (mx.get_active_memory() - base_active_0) / (1024.0**2)
        legacy_peak_mb = mx.get_peak_memory() / (1024.0**2)
        legacy_tensors = len(full_w)

        rope_ref = nn.RoPE(128, traditional=False, base=1000000.0)
        padded_prompts = {
            "T16": ("ab " * 6)[:16],
            "T25": ("ab " * 9)[:25],
            "T48": ("ab " * 17)[:48],
        }

        # Warm eager 14-layer baseline
        backend_eager_warmup = [0, 1, 2, 3]
        _ = _eager_legacy_runtime_extract(full_w, full_emb, backend_eager_warmup, rope_ref)

        eager_by_t: dict[str, Any] = {}
        eager_arrays: dict[str, np.ndarray] = {}
        tmp_tok = MlxQwenResidualBackend(model_dir)
        tmp_tok._ensure_loaded()
        for label, pr in padded_prompts.items():
            ids = tmp_tok._encode_prompt(pr)
            times: list[float] = []
            arr_last: np.ndarray | None = None
            for _ in range(7):
                ts = time.perf_counter()
                arr_last = _eager_legacy_runtime_extract(full_w, full_emb, ids, rope_ref)
                times.append((time.perf_counter() - ts) * 1000.0)
            eager_by_t[label] = {
                "tokens": len(ids),
                "median_ms": round(float(np.median(times)), 2),
                "min_ms": round(float(min(times)), 2),
            }
            assert arr_last is not None
            eager_arrays[label] = arr_last

        sample_ids_mx = mx.array([[0, 5, 12, 31, 60]], dtype=mx.int32)
        expected_emb = full_emb[sample_ids_mx]
        mx.eval(expected_emb)

        del full_w, full_raw, full_emb, tmp_tok
        gc.collect()
        mx.clear_cache()

        # Optimized MlxQwenResidualBackend (half-model mmap + row-only embed)
        mx.reset_peak_memory()
        opt_active_0 = mx.get_active_memory()
        t0 = time.perf_counter()
        backend = MlxQwenResidualBackend(model_dir, layer_start=10, layer_end=14, max_enc_len=64)
        backend._ensure_loaded()
        mx.eval(*backend._weights.values())
        opt_load_ms = (time.perf_counter() - t0) * 1000.0
        opt_active_mb = (mx.get_active_memory() - opt_active_0) / (1024.0**2)
        opt_peak_mb = mx.get_peak_memory() / (1024.0**2)
        row_emb = backend._embed_rows(sample_ids_mx)
        mx.eval(row_emb)
        emb_diff = float(mx.max(mx.abs(expected_emb - row_emb)).item())
        del expected_emb

        backend.warmup()
        opt_by_t: dict[str, Any] = {}
        max_forward_diff = 0.0
        for label, pr in padded_prompts.items():
            times = []
            arr_opt: np.ndarray | None = None
            for _ in range(7):
                ts = time.perf_counter()
                arr_opt = backend.extract_hidden_states(pr)
                times.append((time.perf_counter() - ts) * 1000.0)
            assert arr_opt is not None
            diff = float(np.max(np.abs(arr_opt - eager_arrays[label])))
            max_forward_diff = max(max_forward_diff, diff)
            em = float(eager_by_t[label]["median_ms"])
            om = float(np.median(times))
            opt_by_t[label] = {
                "tokens": eager_by_t[label]["tokens"],
                "median_ms": round(om, 2),
                "min_ms": round(float(min(times)), 2),
                "speedup_vs_eager": round(em / max(om, 1e-6), 2),
                "max_abs_diff": round(diff, 6),
            }

        results["runtime_loading_and_embed"] = {
            "checkpoint_mb": round(model_bytes / (1024.0**2), 2),
            "legacy_full_load_ms": round(legacy_load_ms, 2),
            "selective_half_load_ms": round(opt_load_ms, 2),
            "load_speedup": round(legacy_load_ms / max(opt_load_ms, 1e-6), 2),
            "legacy_tensors": legacy_tensors,
            "selective_tensors": len(backend._weights),
            "legacy_active_mb": round(legacy_active_mb, 2),
            "selective_active_mb": round(opt_active_mb, 2),
            "ram_saved_mb": round(legacy_active_mb - opt_active_mb, 2),
            "legacy_peak_mb": round(legacy_peak_mb, 2),
            "selective_peak_mb": round(opt_peak_mb, 2),
            "row_only_embed_max_abs_diff": emb_diff,
        }
        results["runtime_14layer_forward"] = {
            "eager": eager_by_t,
            "compiled_shapeless": opt_by_t,
            "max_abs_diff_f16": round(max_forward_diff, 6),
        }

        # ------------------------------------------------------------------
        # Benchmark 2: Rust manifold + DirectLatentWasmDecoderMLX parity
        # ------------------------------------------------------------------
        print(
            "3. Benchmarking real DirectLatentWasmDecoder through Rust manifold + MLX SDPA parity..."
        )
        dec_path = CACHE_MODELS_DIR / "direct_latent_decoder_v1.safetensors"
        fix_path = ROOT / "benchmarks" / "fixtures" / "direct_latent_decoder_parity_v1.json"
        dec_bench: dict[str, Any] = {}
        if dec_path.is_file() and fix_path.is_file():
            dec_mlx = _load_direct_weights_cpu(dec_path)
            _verify_batched_parity(dec_mlx, dec_mlx.d_in)
            fix = json.loads(fix_path.read_text(encoding="utf-8"))
            max_fix_diff = 0.0
            for samp in fix["samples"]:
                hs_mx = mx.array([samp["hidden_states"]], dtype=mx.float32)
                with mx.stream(mx.cpu):
                    logits_mx, pred_sig = dec_mlx.first_step_logits(hs_mx, sig_id=None)
                    mx.eval(logits_mx)
                    d_s = float(
                        mx.max(
                            mx.abs(
                                logits_mx - mx.array(samp["first_step_logits"], dtype=mx.float32)
                            )
                        ).item()
                    )
                    max_fix_diff = max(max_fix_diff, d_s)
                    if int(pred_sig) != int(samp["predicted_sig_id"]):
                        raise AssertionError(
                            f"DirectLatentWasmDecoderMLX sig mismatch: {pred_sig} != {samp['predicted_sig_id']}"
                        )

            h_sample = np.asarray(fix["samples"][0]["hidden_states"], dtype=np.float16)
            with LatentSession(binary=binary) as sess:
                sess.ping()
                t_adapter: list[float] = []
                for _ in range(7):
                    ts = time.perf_counter()
                    r_a = sess.synth(
                        h_sample,
                        dtype="f16",
                        adapter_weights=dec_path,
                        param_types=["i32", "i32"],
                        result_type="i32",
                        effort="fast",
                    )
                    t_adapter.append((time.perf_counter() - ts) * 1000.0)
            with LatentSession(
                binary=binary, env={"MANIFOLD_DIRECT_DECODER": str(dec_path)}
            ) as sess:
                sess.ping()
                t_env: list[float] = []
                for _ in range(7):
                    ts = time.perf_counter()
                    r_b = sess.synth(
                        h_sample,
                        dtype="f16",
                        param_types=["i32", "i32"],
                        result_type="i32",
                        effort="fast",
                    )
                    t_env.append((time.perf_counter() - ts) * 1000.0)

            assert r_a["result"]["ir_sha256"] == r_b["result"]["ir_sha256"]
            dec_bench = {
                "available": True,
                "fixture_samples": len(fix["samples"]),
                "mlx_sdpa_vs_fixture_max_abs_diff": round(max_fix_diff, 7),
                "batched_vs_unbatched_parity": True,
                "manifold_adapter_cold_ms": round(t_adapter[0], 2),
                "manifold_adapter_warm_median_ms": round(float(np.median(t_adapter[1:])), 2),
                "manifold_env_cold_ms": round(t_env[0], 2),
                "manifold_env_warm_median_ms": round(float(np.median(t_env[1:])), 2),
                "ir_sha256_prefix": str(r_b["result"]["ir_sha256"])[:16],
            }
        else:
            dec_bench = {"available": False}
            dec_mlx = DirectLatentWasmDecoderMLX(d_in=1536)
            mx.eval(dec_mlx.parameters())
            _verify_batched_parity(dec_mlx, 1536)
        results["rust_direct_decoder_and_sdpa_parity"] = dec_bench

        # ------------------------------------------------------------------
        # Benchmark 3: Stage B Vectorized Compiled + Fused GQA SDPA + async_eval
        # ------------------------------------------------------------------
        print("4. Benchmarking Stage B compiled vectorized injection + fused GQA + async_eval...")
        ext_shim = _DummyExt(model_dir, backend._weights)
        frozen_dec = DirectLatentWasmDecoderMLX(d_in=1536)
        mx.eval(frozen_dec.parameters())

        class _FBBridge(nn.Module):
            def __init__(self, f: LatentFeedbackProjectorMLX, l_blk: QwenMidLoraBlocks) -> None:
                super().__init__()
                self.fb = f
                self.lora = l_blk

        def _make_stage_b() -> tuple[_FBBridge, optim.AdamW]:
            mx.random.seed(6030)
            fb_p = LatentFeedbackProjectorMLX(
                z_dim=Z_DIM, d_hid=FEEDBACK_D_HID, d_out=1536, num_tokens=FEEDBACK_NUM_TOKENS
            )
            l_blk = QwenMidLoraBlocks(ext_shim, layer_start=10, layer_end=14)
            m = _FBBridge(fb_p, l_blk)
            mx.eval(m.parameters())
            return m, optim.AdamW(learning_rate=3.5e-4, weight_decay=0.01)

        rng_b = np.random.default_rng(42)
        bsz_b = 32
        seq_len_b = 16
        seqs_np = [
            rng_b.normal(0.0, 0.2, size=(14 + (i % 12), 1536)).astype(np.float16)
            for i in range(bsz_b)
        ]
        z_obs = mx.array(rng_b.normal(0.0, 0.2, size=(bsz_b, Z_DIM)).astype(np.float32))
        z_spec = mx.array(rng_b.normal(0.0, 0.2, size=(bsz_b, Z_DIM)).astype(np.float32))
        pr = mx.array(rng_b.uniform(0.0, 1.0, size=(bsz_b,)).astype(np.float32))
        sigs = mx.zeros((bsz_b,), dtype=mx.int32)
        inp = mx.full((bsz_b, seq_len_b), TYPED_BOS_ID, dtype=mx.int32)
        tgt = mx.ones((bsz_b, seq_len_b), dtype=mx.int32)
        tmask = mx.ones((bsz_b, seq_len_b), dtype=mx.float32)

        def _ce_loss(logits: mx.array, sig_logits: mx.array) -> mx.array:
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            nll = -mx.take_along_axis(lp, tgt[:, :, None], axis=-1).squeeze(-1)
            ce = mx.sum((0.98 * nll - 0.02 * mx.mean(lp, axis=-1)) * tmask) / mx.maximum(
                mx.sum(tmask), 1.0
            )
            return ce + 0.25 * nn.losses.cross_entropy(sig_logits, sigs, reduction="mean")

        # Forward + Gradient parity check before timing
        m_leg, opt_leg = _make_stage_b()
        m_opt, opt_opt = _make_stage_b()

        def _loss_leg(m: _FBBridge, seq_list: list[np.ndarray]) -> mx.array:
            soft = m.fb(z_obs, z_spec, pr)
            h_in, kv_mask = _inject_h8_batch(seq_list, soft)
            h14 = _legacy_mha_gqa_lora(h_in, kv_mask, m.lora, ext_shim.weights, ext_shim.rope)
            logits, sl = frozen_dec(h14, kv_mask, sigs, inp, training=False)
            return _ce_loss(logits, sl)

        def _loss_opt(
            m: _FBBridge, h_pad: mx.array, kv_mask: mx.array, lengths: mx.array
        ) -> mx.array:
            soft = m.fb(z_obs, z_spec, pr)
            h_in = _inject_h8_batch_vec(h_pad, lengths, soft)
            h14 = m.lora(h_in, kv_mask, ext_shim)
            logits, sl = frozen_dec(h14, kv_mask, sigs, inp, training=False)
            return _ce_loss(logits, sl)

        h_pad_b, kv_b, len_b = _pack_h10_injection_batch(
            seqs_np, max_enc_len=64, num_soft=FEEDBACK_NUM_TOKENS
        )
        l_leg_val, g_leg = nn.value_and_grad(m_leg, _loss_leg)(m_leg, seqs_np)
        l_opt_val, g_opt = nn.value_and_grad(m_opt, _loss_opt)(m_opt, h_pad_b, kv_b, len_b)
        mx.eval(l_leg_val, l_opt_val, g_leg, g_opt)
        sb_loss_diff = float(mx.abs(l_leg_val - l_opt_val).item())
        flat_gl = _flatten_params(g_leg)
        flat_go = _flatten_params(g_opt)
        sb_grad_diff = max(float(mx.max(mx.abs(flat_gl[k] - flat_go[k])).item()) for k in flat_gl)

        # Timing Legacy uncompiled Stage B (5 steps after 1 warmup)
        vg_leg = nn.value_and_grad(m_leg, _loss_leg)
        _l, _g = vg_leg(m_leg, seqs_np)
        opt_leg.update(m_leg, _g)
        mx.eval(m_leg.parameters(), opt_leg.state, _l)
        t_sb_leg: list[float] = []
        for _ in range(5):
            ts = time.perf_counter()
            loss_l, grads_l = vg_leg(m_leg, seqs_np)
            opt_leg.update(m_leg, grads_l)
            mx.eval(m_leg.parameters(), opt_leg.state, loss_l)
            t_sb_leg.append((time.perf_counter() - ts) * 1000.0)

        # Timing Compiled Vectorized Stage B + async_eval (5 steps after 1 warmup)
        vg_opt = nn.value_and_grad(m_opt, _loss_opt)
        state_opt = [m_opt.state, opt_opt.state]

        def _step_opt(hp: mx.array, km: mx.array, ln: mx.array) -> mx.array:
            loss_o, grads_o = vg_opt(m_opt, hp, km, ln)
            opt_opt.update(m_opt, grads_o)
            return loss_o

        compiled_sb = mx.compile(_step_opt, inputs=state_opt, outputs=state_opt)
        lw = compiled_sb(h_pad_b, kv_b, len_b)
        mx.eval(state_opt, lw)
        t_sb_opt: list[float] = []
        t0_all = time.perf_counter()
        prev_l: mx.array | None = None
        for _ in range(5):
            ts = time.perf_counter()
            hp_i, km_i, ln_i = _pack_h10_injection_batch(
                seqs_np, max_enc_len=64, num_soft=FEEDBACK_NUM_TOKENS
            )
            if prev_l is not None:
                _ = float(prev_l.item())
            lo = compiled_sb(hp_i, km_i, ln_i)
            mx.async_eval(state_opt, lo)
            prev_l = lo
            t_sb_opt.append((time.perf_counter() - ts) * 1000.0)
        if prev_l is not None:
            _ = float(prev_l.item())
        sb_opt_total_ms = (time.perf_counter() - t0_all) * 1000.0
        sb_leg_median = float(np.median(t_sb_leg))
        sb_opt_mean = sb_opt_total_ms / 5.0

        results["stage_b_in_llm_training"] = {
            "batch_size": bsz_b,
            "d_model": 1536,
            "legacy_uncompiled_ms_per_step": round(sb_leg_median, 2),
            "compiled_vectorized_ms_per_step": round(sb_opt_mean, 2),
            "speedup": round(sb_leg_median / max(sb_opt_mean, 1e-6), 2),
            "loss_max_abs_diff": round(sb_loss_diff, 7),
            "grad_max_abs_diff": round(sb_grad_diff, 7),
        }

        # ------------------------------------------------------------------
        # Benchmark 4: Packed .safetensors cache vs multi-key .npz (2,000 seqs)
        # ------------------------------------------------------------------
        print(
            "5. Benchmarking packed .safetensors sequence cache vs multi-key .npz (2,000 seqs)..."
        )
        rng_c = np.random.default_rng(99)
        n_seqs = 2000
        hs_seqs = [
            rng_c.normal(0.0, 0.2, size=(20 + (i % 10), 1536)).astype(np.float16)
            for i in range(n_seqs)
        ]
        he_seqs = [
            rng_c.normal(0.0, 0.2, size=(20 + (i % 10), 1536)).astype(np.float16)
            for i in range(n_seqs)
        ]

        npz_path = tmpd / "legacy_cache.npz"
        t0 = time.perf_counter()
        payload_npz = {}
        for i, (a, b) in enumerate(zip(hs_seqs, he_seqs, strict=True)):
            payload_npz[f"hs_{i}"] = a
            payload_npz[f"he_{i}"] = b
        np.savez(npz_path, **payload_npz)
        npz_save_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        with np.load(npz_path) as data:
            npz_hs = [data[f"hs_{i}"] for i in range(n_seqs)]
            npz_he = [data[f"he_{i}"] for i in range(n_seqs)]
        npz_load_ms = (time.perf_counter() - t0) * 1000.0

        st_cache = tmpd / "packed_cache.safetensors"
        t0 = time.perf_counter()
        save_packed_sequence_cache(st_cache, {"hs": hs_seqs, "he": he_seqs})
        st_save_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        st_loaded = load_packed_sequence_cache(st_cache, ("hs", "he"))
        st_load_ms = (time.perf_counter() - t0) * 1000.0

        cache_diff = max(
            max(
                float(np.max(np.abs(npz_hs[i] - st_loaded["hs"][i]))),
                float(np.max(np.abs(npz_he[i] - st_loaded["he"][i]))),
            )
            for i in (0, 500, n_seqs - 1)
        )
        results["packed_sequence_cache"] = {
            "num_sequences": n_seqs,
            "d_model": 1536,
            "npz_bytes": npz_path.stat().st_size,
            "safetensors_bytes": st_cache.stat().st_size,
            "npz_save_ms": round(npz_save_ms, 2),
            "safetensors_save_ms": round(st_save_ms, 2),
            "save_speedup": round(npz_save_ms / max(st_save_ms, 1e-6), 2),
            "npz_load_ms": round(npz_load_ms, 2),
            "safetensors_load_ms": round(st_load_ms, 2),
            "load_speedup": round(npz_load_ms / max(st_load_ms, 1e-6), 2),
            "max_abs_diff": cache_diff,
        }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MLX & Rust optimization stack")
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "mlx_optimizations_v610_results.json",
    )
    args = parser.parse_args()
    res = run_benchmark(args.binary)
    write_clean_json(args.out, res)
    print(f"\nSaved MLX optimization benchmark -> {args.out}")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
