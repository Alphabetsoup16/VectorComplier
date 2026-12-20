"""Offline deterministic tests for `LocalLatentRuntime` and OpenAI-compatible HTTP server."""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import http.server
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from test_sdk import _write_synthetic_direct_decoder  # type: ignore[import-not-found]
from vectorcompiler import (
    AGENT_PRESETS,
    LocalLatentRuntime,
    MlxQwenResidualBackend,
    build_agent_launch_env,
    build_verdict_assumptions,
    classify_request,
    create_latent_http_server,
    detect_model_profile,
    load_safetensors_selective,
    resolve_server_assets,
)
from vectorcompiler import launch as launch_mod


class _FakeBackend:
    def __init__(self, hidden: list[list[float]]) -> None:
        self._hidden = hidden
        self.calls: list[str] = []

    def extract_hidden_states(self, prompt: str) -> list[list[float]]:
        self.calls.append(prompt)
        return self._hidden


class RuntimeAndServerTest(unittest.TestCase):
    def test_local_runtime_compile_and_turn2_hook(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            dec_path = Path(tmpd) / "synth_direct.safetensors"
            _write_synthetic_direct_decoder(dec_path, d_in=64)
            hs = [[0.5] * 64, [-0.25] * 64, [0.1] * 64]
            backend = _FakeBackend(hs)

            seen_turn2: list[str] = []

            def _turn2_hook(
                prompt: str,
                _h: Any,
                _res: dict[str, Any],
                _cases: list[dict[str, Any]],
            ) -> Any:
                seen_turn2.append(prompt)
                return hs

            with LocalLatentRuntime(backend, decoder_weights=dec_path, turn2_fn=_turn2_hook) as rt:
                ping_meta = rt.warmup()
                self.assertTrue(ping_meta["ok"])
                zs = rt.compile_from_prompt(
                    "Return i32 a",
                    param_types=["i32"],
                    result_type="i32",
                    effort="fast",
                    decompile="rust",
                    emit_component=True,
                    verify_component=True,
                )
                self.assertTrue(zs["ok"])
                self.assertEqual(zs["link_strategy"], "direct_latent_zero_shot")
                self.assertEqual(zs["telemetry"]["code_tokens_emitted"], 0)
                self.assertFalse(zs["telemetry"]["turn2_used"])
                self.assertTrue(zs["component"]["ok"])
                self.assertTrue(zs["component"]["component_verified"])
                self.assertIn("fn ", zs["decompile"])

                # Closed-loop solved on Turn-1 does not trigger turn2_fn
                solved = rt.compile_from_prompt(
                    "Add 3 to a",
                    param_types=["i32"],
                    result_type="i32",
                    typed_cases=[
                        {
                            "args": [{"type": "i32", "value": 4}],
                            "expect": {"type": "i32", "value": 7},
                        }
                    ],
                    effort="balanced",
                )
                self.assertTrue(solved["ok"])
                self.assertTrue(solved["solved_cases"])
                self.assertFalse(solved["telemetry"]["turn2_used"])
                self.assertEqual(seen_turn2, [])

                # Deterministic Turn-2 trigger test when Turn-1 reports unsolved public cases
                orig_synth = rt._latent.synth
                call_idx = {"n": 0}

                def _fake_synth(*a: Any, **kw: Any) -> dict[str, Any]:
                    call_idx["n"] += 1
                    if call_idx["n"] == 1:
                        return {"ok": True, "result": {"ok": True, "solved_cases": False}}
                    return orig_synth(*a, **kw)

                rt._latent.synth = _fake_synth  # type: ignore[method-assign]
                try:
                    t2 = rt.compile_from_prompt(
                        "Identity function",
                        param_types=["i32"],
                        result_type="i32",
                        typed_cases=[
                            {
                                "args": [{"type": "i32", "value": 4}],
                                "expect": {"type": "i32", "value": 7},
                            }
                        ],
                        effort="fast",
                    )
                    self.assertTrue(t2["ok"])
                    self.assertTrue(t2["solved_cases"])
                    self.assertTrue(t2["telemetry"]["turn2_used"])
                    self.assertEqual(seen_turn2, ["Identity function"])
                finally:
                    rt._latent.synth = orig_synth  # type: ignore[method-assign]

    def test_openai_compatible_http_server_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            dec_path = Path(tmpd) / "synth_direct.safetensors"
            _write_synthetic_direct_decoder(dec_path, d_in=64)
            hs = [[0.5] * 64, [-0.25] * 64, [0.1] * 64]
            backend = _FakeBackend(hs)

            with LocalLatentRuntime(backend, decoder_weights=dec_path) as rt:
                srv = create_latent_http_server(rt, host="127.0.0.1", port=0)
                port = srv.server_address[1]
                thr = threading.Thread(target=srv.serve_forever, daemon=True)
                thr.start()
                try:
                    base = f"http://127.0.0.1:{port}"
                    with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
                        health = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(health["ok"])
                    self.assertEqual(health["runtime"], "vectorcompiler-local-latent")

                    with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as resp:
                        models = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(models["data"][0]["id"], "vectorcompiler/local-latent")

                    compile_req = urllib.request.Request(
                        f"{base}/v1/latent/compile",
                        data=json.dumps(
                            {
                                "prompt": "Return i32 identity",
                                "param_types": ["i32"],
                                "result_type": "i32",
                                "emit_component": True,
                                "verify_component": True,
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(compile_req, timeout=10) as resp:
                        comp = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(comp["ok"])
                    self.assertTrue(comp["component"]["component_verified"])

                    chat_req = urllib.request.Request(
                        f"{base}/v1/chat/completions",
                        data=json.dumps(
                            {
                                "model": "vectorcompiler/local-latent",
                                "messages": [{"role": "user", "content": "Return i32 argument"}],
                                "param_types": ["i32"],
                                "result_type": "i32",
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(chat_req, timeout=10) as resp:
                        chat = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(chat["object"], "chat.completion")
                    self.assertEqual(chat["usage"]["completion_tokens"], 0)
                    self.assertTrue(chat["vectorcompiler"]["ok"])
                    self.assertIn("code_tokens=0", chat["choices"][0]["message"]["content"])

                    # Anthropic /v1/messages JSON response
                    anth_req = urllib.request.Request(
                        f"{base}/v1/messages",
                        data=json.dumps(
                            {
                                "model": "vectorcompiler/local-latent",
                                "max_tokens": 128,
                                "system": "compile in latent space",
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": [
                                            {"type": "text", "text": "Return i32 argument"}
                                        ],
                                    }
                                ],
                                "param_types": ["i32"],
                                "result_type": "i32",
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(anth_req, timeout=10) as resp:
                        anth = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(anth["type"], "message")
                    self.assertEqual(anth["role"], "assistant")
                    self.assertEqual(anth["stop_reason"], "end_turn")
                    self.assertEqual(anth["content"][0]["type"], "text")
                    self.assertIn("code_tokens=0", anth["content"][0]["text"])
                    self.assertTrue(anth["vectorcompiler"]["ok"])

                    # Anthropic /v1/messages?beta=true SSE stream=true response
                    anth_sse_req = urllib.request.Request(
                        f"{base}/v1/messages?beta=true",
                        data=json.dumps(
                            {
                                "model": "vectorcompiler/local-latent",
                                "max_tokens": 128,
                                "stream": True,
                                "messages": [{"role": "user", "content": "Return i32 argument"}],
                                "param_types": ["i32"],
                                "result_type": "i32",
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(anth_sse_req, timeout=10) as resp:
                        self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                        sse_text = resp.read().decode("utf-8")
                    for ev in (
                        "event: message_start",
                        "event: content_block_start",
                        "event: content_block_delta",
                        "event: content_block_stop",
                        "event: message_delta",
                        "event: message_stop",
                    ):
                        self.assertIn(ev, sse_text)
                    self.assertIn("code_tokens=0", sse_text)

                    bad_req = urllib.request.Request(
                        f"{base}/v1/latent/compile",
                        data=json.dumps({"prompt": ""}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(bad_req, timeout=5)
                    self.assertEqual(ctx.exception.code, 400)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thr.join(timeout=2)

    def test_selective_mmap_and_compiled_shapeless_mlx_backend(self) -> None:
        try:
            import mlx.core as mx
            import numpy as np
        except ImportError:
            self.skipTest("MLX not installed in active interpreter")

        def _build_synthetic_4bit_qwen(
            root: Path,
            *,
            sharded: bool = False,
            dtype_name: str = "float16",
        ) -> tuple[dict[str, Any], dict[str, str]]:
            mx_dt = mx.bfloat16 if dtype_name == "bfloat16" else mx.float16
            rng = np.random.default_rng(2026)
            vocab_size = 64
            d_model = 128
            n_layers = 4
            n_heads = 2
            n_kv_heads = 2
            inter = 256

            def _quant(rows: int, cols: int) -> tuple[Any, Any, Any]:
                w = mx.array(rng.normal(0.0, 0.05, size=(rows, cols))).astype(mx_dt)
                return mx.quantize(w, group_size=64, bits=4)

            tensors: dict[str, Any] = {}
            ew, es, eb = _quant(vocab_size, d_model)
            tensors["model.embed_tokens.weight"] = ew
            tensors["model.embed_tokens.scales"] = es
            tensors["model.embed_tokens.biases"] = eb

            for li in range(n_layers):
                p = f"model.layers.{li}"
                tensors[f"{p}.input_layernorm.weight"] = mx.ones((d_model,), dtype=mx_dt)
                tensors[f"{p}.post_attention_layernorm.weight"] = mx.ones((d_model,), dtype=mx_dt)
                for proj, (r, c, bias) in (
                    ("self_attn.q_proj", (d_model, d_model, True)),
                    ("self_attn.k_proj", (d_model, d_model, True)),
                    ("self_attn.v_proj", (d_model, d_model, True)),
                    ("self_attn.o_proj", (d_model, d_model, False)),
                    ("mlp.gate_proj", (inter, d_model, False)),
                    ("mlp.up_proj", (inter, d_model, False)),
                    ("mlp.down_proj", (d_model, inter, False)),
                ):
                    pw, ps, pb = _quant(r, c)
                    tensors[f"{p}.{proj}.weight"] = pw
                    tensors[f"{p}.{proj}.scales"] = ps
                    tensors[f"{p}.{proj}.biases"] = pb
                    if bias:
                        tensors[f"{p}.{proj}.bias"] = mx.zeros((r,), dtype=mx_dt)

            tensors["model.norm.weight"] = mx.ones((d_model,), dtype=mx_dt)
            tensors["extra.i32"] = mx.array([1, -2, 3], dtype=mx.int32)
            tensors["extra.f32"] = mx.array(2.5, dtype=mx.float32)

            cfg = {
                "hidden_size": d_model,
                "num_hidden_layers": n_layers,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv_heads,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "quantization": {"group_size": 64, "bits": 4},
            }
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

            tokens = [chr(ord("a") + i) for i in range(26)] + [" ", "!", "0", "1", "a!", "ab"]
            vocab = {tok: i for i, tok in enumerate(tokens)}
            vocab.update({f"tok_{i}": i for i in range(len(vocab), vocab_size)})
            (root / "tokenizer.json").write_text(
                json.dumps({"model": {"vocab": vocab, "merges": []}}),
                encoding="utf-8",
            )

            weight_map: dict[str, str] = {}
            if sharded:
                s0 = {k: v for k, v in tensors.items() if "layers.0." in k or "embed" in k}
                s1 = {k: v for k, v in tensors.items() if k not in s0}
                mx.save_safetensors(str(root / "model-00001-of-00002.safetensors"), s0)
                mx.save_safetensors(str(root / "model-00002-of-00002.safetensors"), s1)
                for k in s0:
                    weight_map[k] = "model-00001-of-00002.safetensors"
                for k in s1:
                    weight_map[k] = "model-00002-of-00002.safetensors"
                (root / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": weight_map}),
                    encoding="utf-8",
                )
            else:
                mx.save_safetensors(str(root / "model.safetensors"), tensors)
                for k in tensors:
                    weight_map[k] = "model.safetensors"
            return tensors, weight_map

        with tempfile.TemporaryDirectory() as tmpd:
            # 1. Single-file selective mmap parity across F32/F16/BF16/I32/U32
            single_dir = Path(tmpd) / "single"
            single_dir.mkdir()
            orig_t, _ = _build_synthetic_4bit_qwen(single_dir, sharded=False, dtype_name="bfloat16")
            sel = load_safetensors_selective(
                single_dir / "model.safetensors",
                keep_predicate=lambda k: k.startswith("extra.") or "layers.0." in k,
            )
            self.assertIn("extra.i32", sel)
            self.assertIn("extra.f32", sel)
            self.assertFalse(any("layers.2." in k for k in sel))
            for k, v in sel.items():
                diff = float(
                    mx.max(mx.abs(v.astype(mx.float32) - orig_t[k].astype(mx.float32))).item()
                )
                self.assertEqual(diff, 0.0, f"mismatch on key {k}")

            # 2. Sharded directory + MlxQwenResidualBackend compiled shapeless & row dequant parity
            shard_dir = Path(tmpd) / "sharded"
            shard_dir.mkdir()
            orig_f16, _ = _build_synthetic_4bit_qwen(shard_dir, sharded=True, dtype_name="float16")
            backend = MlxQwenResidualBackend(shard_dir, layer_start=1, layer_end=2, max_enc_len=32)
            backend.warmup()

            self.assertTrue(any(k.startswith("model.layers.1.") for k in backend._weights))
            self.assertFalse(any(k.startswith("model.layers.2.") for k in backend._weights))
            self.assertFalse(any(k.startswith("model.layers.3.") for k in backend._weights))
            self.assertNotIn("model.norm.weight", backend._weights)

            # Row-only embedding parity vs full dequantization
            full_emb = mx.dequantize(
                orig_f16["model.embed_tokens.weight"],
                orig_f16["model.embed_tokens.scales"],
                orig_f16["model.embed_tokens.biases"],
                group_size=64,
                bits=4,
            ).astype(mx.float16)
            ids_mx = mx.array([[0, 5, 11, 2, 19]], dtype=mx.int32)
            row_emb = backend._embed_rows(ids_mx)
            mx.eval(full_emb, row_emb)
            self.assertEqual(float(mx.max(mx.abs(full_emb[ids_mx] - row_emb)).item()), 0.0)

            # Variable prompt lengths T in {1, 3, 12, 24}: compiled vs eager parity & H_start cache
            prompts = ["a", "abc", "abacab abcda", "abcdefghijkl abcd efgh 01"]
            for pr in prompts:
                h_end = backend.extract_hidden_states(pr)
                self.assertEqual(h_end.dtype, np.float16)
                self.assertEqual(h_end.ndim, 2)
                self.assertTrue(h_end.flags["C_CONTIGUOUS"])
                h_start = backend.cached_h_start(pr)
                self.assertIsNotNone(h_start)
                assert h_start is not None
                self.assertEqual(h_start.shape, h_end.shape)

                ids = backend._encode_prompt(pr)
                es, ee = backend._eager_forward(mx.array([ids], dtype=mx.int32))
                mx.eval(es, ee)
                diff_e = float(
                    np.max(np.abs(np.array(ee[0].astype(mx.float16), copy=False) - h_end))
                )
                diff_s = float(
                    np.max(np.abs(np.array(es[0].astype(mx.float16), copy=False) - h_start))
                )
                self.assertLessEqual(diff_e, 1e-3)
                self.assertLessEqual(diff_s, 1e-3)

            # 3. Synthetic Turn-1 Mid-LoRA + Feedback Projector + Turn-2 LoRA refinement
            d_m = 128
            kv_d = 128
            rank = 4
            alpha = 8.0
            scale = alpha / float(rank)

            rng = np.random.default_rng(17)
            qa = mx.array(rng.normal(0.0, 0.2, size=(rank, d_m)).astype(np.float32))
            qb = mx.array(rng.normal(0.0, 0.2, size=(d_m, rank)).astype(np.float32))
            va = mx.array(rng.normal(0.0, 0.2, size=(rank, d_m)).astype(np.float32))
            vb = mx.array(rng.normal(0.0, 0.2, size=(kv_d, rank)).astype(np.float32))
            oa = mx.array(rng.normal(0.0, 0.2, size=(rank, d_m)).astype(np.float32))
            ob = mx.array(rng.normal(0.0, 0.2, size=(d_m, rank)).astype(np.float32))

            lora_path = Path(tmpd) / "synth_mid_lora.safetensors"
            mx.save_safetensors(
                str(lora_path),
                {
                    "layer_adapters.0.q_proj.lora_a": qa.astype(mx.float16),
                    "layer_adapters.0.q_proj.lora_b": qb.astype(mx.float16),
                    "layer_adapters.0.v_proj.lora_a": va.astype(mx.float16),
                    "layer_adapters.0.v_proj.lora_b": vb.astype(mx.float16),
                    "layer_adapters.0.o_proj.lora_a": oa.astype(mx.float16),
                    "layer_adapters.0.o_proj.lora_b": ob.astype(mx.float16),
                },
                metadata={
                    "arch": "qwen25_mid_lora_v1",
                    "layer_start": "1",
                    "layer_end": "2",
                    "rank": str(rank),
                    "alpha": str(int(alpha)),
                },
            )

            z_dim = 8
            d_hid = 16
            num_toks = 4
            fb_in = 3 * z_dim + 1
            fb_path = Path(tmpd) / "synth_fb_proj.safetensors"
            fb_tensors = {
                "ln_in.weight": mx.ones((fb_in,), dtype=mx.float32),
                "ln_in.bias": mx.zeros((fb_in,), dtype=mx.float32),
                "fc1.weight": mx.array(
                    rng.normal(0.0, 0.1, size=(d_hid, fb_in)).astype(np.float32)
                ),
                "fc1.bias": mx.zeros((d_hid,), dtype=mx.float32),
                "fc2.weight": mx.array(
                    rng.normal(0.0, 0.1, size=(d_hid, d_hid)).astype(np.float32)
                ),
                "fc2.bias": mx.zeros((d_hid,), dtype=mx.float32),
                "fc_out.weight": mx.array(
                    rng.normal(0.0, 0.1, size=(num_toks * d_m, d_hid)).astype(np.float32)
                ),
                "fc_out.bias": mx.zeros((num_toks * d_m,), dtype=mx.float32),
                "pos_emb": mx.zeros((num_toks, d_m), dtype=mx.float32),
                "ln_out.weight": mx.ones((d_m,), dtype=mx.float32),
                "ln_out.bias": mx.zeros((d_m,), dtype=mx.float32),
            }
            mx.save_safetensors(
                str(fb_path),
                fb_tensors,
                metadata={
                    "arch": "latent_feedback_proj_v1",
                    "z_dim": str(z_dim),
                    "d_hid": str(d_hid),
                    "d_out": str(d_m),
                    "num_tokens": str(num_toks),
                },
            )

            # Metadata infers layer_start=1, layer_end=2 automatically when omitted.
            lora_backend = MlxQwenResidualBackend(
                shard_dir,
                max_enc_len=32,
                lora_weights=lora_path,
                feedback_proj_weights=fb_path,
                feedback_lora_weights=lora_path,
            )
            lora_backend.warmup()
            self.assertEqual(lora_backend._layer_start, 1)
            self.assertEqual(lora_backend._layer_end, 2)
            self.assertAlmostEqual(lora_backend._turn1_lora[1], scale)

            h_base = backend.extract_hidden_states("abc")
            h_lora = lora_backend.extract_hidden_states("abc")
            self.assertEqual(h_lora.shape, h_base.shape)
            self.assertGreater(float(np.max(np.abs(h_lora - h_base))), 1e-3)

            z_o = rng.normal(0.0, 0.5, size=(z_dim,)).astype(np.float32)
            z_s = rng.normal(0.0, 0.5, size=(z_dim,)).astype(np.float32)
            soft = lora_backend.project_feedback_tokens(z_o, z_s, 0.25)
            self.assertEqual(soft.shape, (num_toks, d_m))
            self.assertEqual(soft.dtype, np.float32)

            # LayerNorm output has zero mean and unit std across d_m for each soft token
            self.assertLess(float(np.max(np.abs(np.mean(soft, axis=-1)))), 1e-4)
            h_t2 = lora_backend.refine_turn2_hidden("abc", soft)
            self.assertEqual(h_t2.dtype, np.float16)
            self.assertTrue(h_t2.flags["C_CONTIGUOUS"])
            h_s_abc = lora_backend.cached_h_start("abc")
            assert h_s_abc is not None
            self.assertEqual(h_t2.shape, (h_s_abc.shape[0] + num_toks, d_m))
            lora_backend.close()
            backend.close()

    def test_7b_asset_discovery_launch_presets_and_builtin_turn2(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            root = Path(tmpd)
            m7 = root / "model_7b"
            m15 = root / "model_15b"
            cache = root / "cache"
            m7.mkdir()
            m15.mkdir()
            cache.mkdir()
            (m7 / "config.json").write_text(json.dumps({"hidden_size": 3584}), encoding="utf-8")
            (m15 / "config.json").write_text(json.dumps({"hidden_size": 1536}), encoding="utf-8")

            self.assertEqual(detect_model_profile(m7), "7b")
            self.assertEqual(detect_model_profile(m15), "1.5b")

            test_bytes = b"TEST"
            test_sha = hashlib.sha256(test_bytes).hexdigest()
            manifest = {
                "schema_version": 2,
                "release_repo": "Alphabetsoup16/VectorComplier",
                "release_tag": "models-v7.0.0",
                "models": [
                    {
                        "path": f"models/{name}",
                        "sha256": test_sha,
                        "bytes": len(test_bytes),
                        "arch": "test",
                        "role": "default",
                        "storage": "release",
                        "asset": name,
                    }
                    for name in (
                        "direct_latent_decoder_7b_v1.safetensors",
                        "qwen25_7b_mid_lora_v1.safetensors",
                        "direct_in_llm_feedback_proj_7b_v1.safetensors",
                        "qwen25_7b_feedback_lora_v1.safetensors",
                        "direct_latent_decoder_v1.safetensors",
                        "direct_in_llm_feedback_proj_v1.safetensors",
                        "qwen25_15b_feedback_lora_v1.safetensors",
                    )
                ],
            }
            for item in manifest["models"]:
                (cache / item["asset"]).write_bytes(test_bytes)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            res7 = resolve_server_assets(m7, manifest_path=manifest_path, cache_dir=cache)
            self.assertTrue(
                str(res7["decoder"]).endswith("direct_latent_decoder_7b_v1.safetensors")
            )
            self.assertIsNone(res7["lora"])
            self.assertTrue(
                str(res7["feedback_proj"]).endswith("direct_in_llm_feedback_proj_7b_v1.safetensors")
            )
            self.assertTrue(
                str(res7["feedback_lora"]).endswith("qwen25_7b_feedback_lora_v1.safetensors")
            )
            custom_lora = root / "custom_mid_lora.safetensors"
            res7_override = resolve_server_assets(
                m7,
                lora_weights=custom_lora,
                manifest_path=manifest_path,
                cache_dir=cache,
            )
            self.assertEqual(res7_override["lora"], str(custom_lora))

            res15 = resolve_server_assets(m15, manifest_path=manifest_path, cache_dir=cache)
            self.assertTrue(str(res15["decoder"]).endswith("direct_latent_decoder_v1.safetensors"))
            self.assertIsNone(res15["lora"])

            # Launch preset env mapping + dry-run + live pass-through subprocess
            self.assertEqual(set(AGENT_PRESETS), {"claude", "codex", "hermes", "aider", "openai"})
            c_env = build_agent_launch_env("claude", "http://127.0.0.1:8787/v1/", base_env={})
            self.assertEqual(c_env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8787")
            self.assertEqual(c_env["ANTHROPIC_MODEL"], "vectorcompiler/local-latent")

            x_env = build_agent_launch_env("codex", "http://127.0.0.1:8787", base_env={})
            self.assertEqual(x_env["OPENAI_BASE_URL"], "http://127.0.0.1:8787/v1")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = launch_mod.main(
                    ["claude", "--url", "http://127.0.0.1:8787", "--dry-run", "--", "-p", "sum"]
                )
            self.assertEqual(rc, 0)
            self.assertIn("ANTHROPIC_BASE_URL=http://127.0.0.1:8787", buf.getvalue())
            self.assertIn("claude -p sum", buf.getvalue())

            rc_live = launch_mod.main(
                [
                    "openai",
                    "--url",
                    "http://127.0.0.1:8787",
                    "--",
                    sys.executable,
                    "-c",
                    "import os, sys; sys.exit(0 if os.environ.get('OPENAI_BASE_URL') == 'http://127.0.0.1:8787/v1' else 3)",
                ]
            )
            self.assertEqual(rc_live, 0)

            # Built-in backend feedback projection Turn-2 path when turn2_fn is None
            dec_path = root / "synth_direct.safetensors"
            _write_synthetic_direct_decoder(dec_path, d_in=64)
            hs = [[0.5] * 64, [-0.25] * 64, [0.1] * 64]

            class _FbBackend(_FakeBackend):
                _fb_proj = object()

                def __init__(self, hidden: list[list[float]]) -> None:
                    super().__init__(hidden)
                    self.projected: list[float] = []

                def project_feedback_tokens(
                    self, _z_obs: Any, _z_spec: Any, pass_rate: float
                ) -> list[list[float]]:
                    self.projected.append(pass_rate)
                    return [[0.2] * 64]

                def refine_turn2_hidden(self, _prompt: str, _soft: Any) -> list[list[float]]:
                    return self._hidden

            fb_backend = _FbBackend(hs)
            with LocalLatentRuntime(fb_backend, decoder_weights=dec_path) as rt:
                orig_synth = rt._latent.synth
                calls = {"n": 0}

                def _fb_synth(*a: Any, **kw: Any) -> dict[str, Any]:
                    calls["n"] += 1
                    if calls["n"] == 1:
                        return {
                            "ok": True,
                            "result": {
                                "ok": True,
                                "solved_cases": False,
                                "cases_passed": 1,
                                "cases_total": 4,
                            },
                            "z_obs": [0.1] * 8,
                            "z_spec": [0.2] * 8,
                        }
                    return orig_synth(*a, **kw)

                rt._latent.synth = _fb_synth  # type: ignore[method-assign]
                try:
                    out = rt.compile_from_prompt(
                        "Add 3 to a",
                        param_types=["i32"],
                        result_type="i32",
                        typed_cases=[
                            {
                                "args": [{"type": "i32", "value": 4}],
                                "expect": {"type": "i32", "value": 7},
                            }
                        ],
                        effort="balanced",
                    )
                    self.assertTrue(out["ok"])
                    self.assertTrue(out["solved_cases"])
                    self.assertTrue(out["telemetry"]["turn2_used"])
                    self.assertEqual(fb_backend.projected, [0.25])
                finally:
                    rt._latent.synth = orig_synth  # type: ignore[method-assign]

    def test_hybrid_router_verdict_assumptions_and_upstream_proxy(self) -> None:
        # 1. Pure classifier & Rattle-style verdict_assumptions unit checks
        self.assertEqual(
            classify_request(
                {"messages": [{"role": "user", "content": "Return i32 xor of a and b"}]},
                route_mode="hybrid",
            ).target,
            "latent",
        )
        self.assertEqual(
            classify_request(
                {
                    "messages": [
                        {"role": "user", "content": "Review git diff in crates/vc-ir/src/lib.rs"}
                    ]
                },
                route_mode="hybrid",
            ).target,
            "upstream",
        )
        self.assertEqual(
            classify_request(
                {
                    "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
                    "messages": [{"role": "user", "content": "Return i32 a + b"}],
                },
                route_mode="hybrid",
            ).target,
            "upstream",
        )
        self.assertEqual(
            classify_request(
                {"messages": [{"role": "user", "content": "Return i32 a + b"}]},
                route_mode="hybrid",
                headers={"X-VectorCompiler-Route": "upstream"},
            ).target,
            "upstream",
        )

        va = build_verdict_assumptions(
            {
                "ok": True,
                "wasm_bytes": 42,
                "formal_equivalent": None,
                "solved_cases": True,
                "cases_passed": 3,
                "cases_total": 3,
                "module": {"imports": [{"module": "env", "name": "log_i32"}]},
            },
            typed_cases=[{"args": [], "expect": {"type": "i32", "value": 0}}],
        )
        self.assertEqual(va["tier"], "verified_cases_bounded")
        self.assertEqual(va["host_import_axioms"], ["env.log_i32"])
        self.assertTrue(va["anti_gaming"])
        self.assertTrue(va["resource_bounds"]["fuel_bounded"])

        # 2. End-to-end hybrid HTTP/SSE server + fail-closed upstream fallback
        upstream_hits: list[dict[str, Any]] = []

        class _MockUpstream(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_POST(self) -> None:
                raw_len = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(raw_len)
                body = json.loads(raw.decode("utf-8"))
                upstream_hits.append(
                    {
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "x_api_key": self.headers.get("x-api-key"),
                        "body": body,
                    }
                )
                if self.path.startswith("/v1/messages") and body.get("stream"):
                    sse = (
                        b'event: message_start\ndata: {"type":"message_start","message":{"id":"up_1"}}\n\n'
                        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"upstream sse ok"}}\n\n'
                        b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    self.wfile.flush()
                    return
                if self.path.startswith("/v1/messages"):
                    payload = {
                        "id": "up_msg",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "upstream anthropic"}],
                    }
                else:
                    payload = {
                        "id": "up_chat",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "upstream openai"},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        up_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
        up_port = up_srv.server_address[1]
        up_thr = threading.Thread(target=up_srv.serve_forever, daemon=True)
        up_thr.start()

        try:
            with tempfile.TemporaryDirectory() as tmpd:
                dec_path = Path(tmpd) / "synth_direct.safetensors"
                _write_synthetic_direct_decoder(dec_path, d_in=64)
                hs = [[0.5] * 64, [-0.25] * 64, [0.1] * 64]
                backend = _FakeBackend(hs)

                with LocalLatentRuntime(backend, decoder_weights=dec_path) as rt:
                    srv = create_latent_http_server(
                        rt,
                        host="127.0.0.1",
                        port=0,
                        route_mode="auto",
                        upstream_url=f"http://127.0.0.1:{up_port}",
                        upstream_api_key="sk-test",
                        upstream_model="claude-mock",
                    )
                    port = srv.server_address[1]
                    thr = threading.Thread(target=srv.serve_forever, daemon=True)
                    thr.start()
                    try:
                        base = f"http://127.0.0.1:{port}"

                        # (a) Tool-use turn routes directly to upstream with rewritten model + auth
                        tool_req = urllib.request.Request(
                            f"{base}/v1/chat/completions",
                            data=json.dumps(
                                {
                                    "model": "vectorcompiler/local-latent",
                                    "tools": [{"type": "function", "function": {"name": "bash"}}],
                                    "messages": [{"role": "user", "content": "Run pytest"}],
                                }
                            ).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(tool_req, timeout=10) as resp:
                            self.assertEqual(resp.headers.get("X-VectorCompiler-Route"), "upstream")
                            up_chat = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(
                            up_chat["choices"][0]["message"]["content"], "upstream openai"
                        )
                        self.assertEqual(upstream_hits[-1]["auth"], "Bearer sk-test")
                        self.assertEqual(upstream_hits[-1]["body"]["model"], "claude-mock")

                        # (b) Explicit pure kernel spec routes to latent & returns verdict_assumptions
                        ker_req = urllib.request.Request(
                            f"{base}/v1/chat/completions",
                            data=json.dumps(
                                {
                                    "model": "vectorcompiler/local-latent",
                                    "messages": [
                                        {"role": "user", "content": "Return i32 argument"}
                                    ],
                                    "param_types": ["i32"],
                                    "result_type": "i32",
                                }
                            ).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(ker_req, timeout=10) as resp:
                            self.assertEqual(resp.headers.get("X-VectorCompiler-Route"), "latent")
                            ker = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(
                            ker["verdict_assumptions"]["tier"],
                            "valid_wasm_unverified_zero_shot",
                        )

                        # (c) Anthropic SSE stream passthrough preserves ?beta=true and x-api-key
                        sse_req = urllib.request.Request(
                            f"{base}/v1/messages?beta=true",
                            data=json.dumps(
                                {
                                    "model": "vectorcompiler/local-latent",
                                    "stream": True,
                                    "messages": [
                                        {
                                            "role": "user",
                                            "content": [
                                                {
                                                    "type": "tool_result",
                                                    "tool_use_id": "t1",
                                                    "content": "ok",
                                                }
                                            ],
                                        }
                                    ],
                                }
                            ).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(sse_req, timeout=10) as resp:
                            self.assertEqual(resp.headers.get("X-VectorCompiler-Route"), "upstream")
                            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                            sse_out = resp.read().decode("utf-8")
                        self.assertIn("upstream sse ok", sse_out)
                        self.assertEqual(upstream_hits[-1]["path"], "/v1/messages?beta=true")
                        self.assertEqual(upstream_hits[-1]["x_api_key"], "sk-test")

                        # (d) Header override forces upstream even on pure kernel prompt
                        hdr_req = urllib.request.Request(
                            f"{base}/v1/messages",
                            data=json.dumps(
                                {
                                    "model": "vectorcompiler/local-latent",
                                    "messages": [
                                        {"role": "user", "content": "Return i32 argument"}
                                    ],
                                    "param_types": ["i32"],
                                    "result_type": "i32",
                                }
                            ).encode("utf-8"),
                            headers={
                                "Content-Type": "application/json",
                                "X-VectorCompiler-Route": "upstream",
                            },
                            method="POST",
                        )
                        with urllib.request.urlopen(hdr_req, timeout=10) as resp:
                            self.assertEqual(resp.headers.get("X-VectorCompiler-Route"), "upstream")
                            hdr_out = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(hdr_out["content"][0]["text"], "upstream anthropic")

                        # (e) Fail-closed anti-gaming fallback when latent misses typed_cases
                        orig_synth = rt._latent.synth
                        rt._latent.synth = lambda *_a, **_kw: {  # type: ignore[method-assign]
                            "ok": True,
                            "result": {"ok": True, "solved_cases": False},
                        }
                        try:
                            fb_req = urllib.request.Request(
                                f"{base}/v1/chat/completions",
                                data=json.dumps(
                                    {
                                        "model": "vectorcompiler/local-latent",
                                        "messages": [{"role": "user", "content": "Compute f(a)"}],
                                        "param_types": ["i32"],
                                        "result_type": "i32",
                                        "typed_cases": [
                                            {
                                                "args": [{"type": "i32", "value": 1}],
                                                "expect": {"type": "i32", "value": 99},
                                            }
                                        ],
                                    }
                                ).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                                method="POST",
                            )
                            with urllib.request.urlopen(fb_req, timeout=10) as resp:
                                self.assertEqual(
                                    resp.headers.get("X-VectorCompiler-Route"),
                                    "upstream_fallback",
                                )
                        finally:
                            rt._latent.synth = orig_synth  # type: ignore[method-assign]

                        with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
                            health = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(health["route_mode"], "hybrid")
                        self.assertTrue(health["upstream_configured"])
                        self.assertEqual(
                            health["route_counts"],
                            {"latent": 1, "upstream": 3, "upstream_fallback": 1},
                        )
                    finally:
                        srv.shutdown()
                        srv.server_close()
                        thr.join(timeout=2)
        finally:
            up_srv.shutdown()
            up_srv.server_close()
            up_thr.join(timeout=2)

    def test_mlx_backend_thread_affinity_and_close(self) -> None:
        backend = MlxQwenResidualBackend(Path("/nonexistent/model"))
        observed_threads: list[int] = []

        def record_nested() -> tuple[int, int]:
            outer = threading.get_ident()
            inner = backend._run_on_mlx_thread(threading.get_ident)
            return outer, inner

        try:
            t_main_out, t_main_in = backend._run_on_mlx_thread(record_nested)
            self.assertEqual(t_main_out, t_main_in)
            observed_threads.append(t_main_out)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futs = [pool.submit(backend._run_on_mlx_thread, record_nested) for _ in range(4)]
                for f in futs:
                    o, i = f.result(timeout=5)
                    self.assertEqual(o, i)
                    observed_threads.append(o)

            self.assertEqual(len(set(observed_threads)), 1)
            self.assertNotEqual(observed_threads[0], threading.get_ident())
        finally:
            backend.close()
            self.assertIsNone(backend._mlx_executor)

    def test_native_wasm_head_metadata_validation(self) -> None:
        from vectorcompiler.mlx_runtime import load_native_wasm_head_metadata

        with tempfile.TemporaryDirectory() as tmpd:
            good_p = Path(tmpd) / "good.safetensors"
            hdr = json.dumps(
                {
                    "__metadata__": {
                        "arch": "qwen25_native_wasm_head_v1",
                        "backbone_family": "qwen2",
                        "d_model": "3584",
                        "layer_split": "20",
                        "n_layers": "28",
                        "vocab_size": "120",
                        "max_sigs": "8",
                        "lora_rank": "16",
                        "lora_alpha": "32.0",
                    }
                }
            ).encode("utf-8")
            good_p.write_bytes(len(hdr).to_bytes(8, "little") + hdr)
            meta = load_native_wasm_head_metadata(good_p)
            self.assertEqual(meta["arch"], "qwen25_native_wasm_head_v1")
            self.assertEqual(meta["vocab_size"], 120)
            self.assertEqual(meta["layer_split"], 20)
            self.assertEqual(meta["lora_targets"], ["q_proj", "k_proj", "v_proj", "o_proj"])
            backend = MlxQwenResidualBackend(tmpd, native_wasm_head_weights=good_p)
            self.assertEqual(backend.native_head_metadata, meta)

            all_p = Path(tmpd) / "all_targets.safetensors"
            all_hdr = json.dumps(
                {
                    "__metadata__": {
                        "arch": "qwen25_native_wasm_head_v1",
                        "backbone_family": "qwen2",
                        "d_model": "3584",
                        "layer_split": "20",
                        "n_layers": "28",
                        "vocab_size": "120",
                        "max_sigs": "8",
                        "lora_rank": "32",
                        "lora_alpha": "64.0",
                        "lora_targets": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                    }
                }
            ).encode("utf-8")
            all_p.write_bytes(len(all_hdr).to_bytes(8, "little") + all_hdr)
            all_meta = load_native_wasm_head_metadata(all_p)
            self.assertEqual(all_meta["lora_rank"], 32)
            self.assertEqual(
                all_meta["lora_targets"],
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            self.assertEqual(all_meta["num_think_tokens"], 0)
            self.assertEqual(all_meta["prompt_conditioning"], "none")
            self.assertEqual(all_meta["max_prompt_len"], 64)

            v16_p = Path(tmpd) / "v16.safetensors"
            v16_hdr = json.dumps(
                {
                    "__metadata__": {
                        "arch": "qwen25_native_wasm_head_v1",
                        "backbone_family": "qwen3",
                        "d_model": "5120",
                        "layer_split": "32",
                        "n_layers": "40",
                        "vocab_size": "120",
                        "max_sigs": "8",
                        "lora_rank": "32",
                        "lora_alpha": "64.0",
                        "lora_targets": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                        "num_think_tokens": "4",
                        "prompt_conditioning": "sig_header_v1",
                        "max_prompt_len": "96",
                    }
                }
            ).encode("utf-8")
            v16_p.write_bytes(len(v16_hdr).to_bytes(8, "little") + v16_hdr)
            v16_meta = load_native_wasm_head_metadata(v16_p)
            self.assertEqual(v16_meta["num_think_tokens"], 4)
            self.assertEqual(v16_meta["prompt_conditioning"], "sig_header_v1")
            self.assertEqual(v16_meta["max_prompt_len"], 96)

            bad_p = Path(tmpd) / "bad.safetensors"
            bad_hdr = json.dumps({"__metadata__": {"arch": "wrong_arch"}}).encode("utf-8")
            bad_p.write_bytes(len(bad_hdr).to_bytes(8, "little") + bad_hdr)
            with self.assertRaises(ValueError):
                load_native_wasm_head_metadata(bad_p)

    def test_sig_header_v1_parity_across_sdk_and_cloud_trainers(self) -> None:
        import importlib.util

        from vectorcompiler.prompt_conditioning import format_row_prompt, format_sig_header_v1

        repo_root = Path(__file__).resolve().parents[3]

        def _load_mod(name: str, rel: str) -> Any:
            spec = importlib.util.spec_from_file_location(name, repo_root / rel)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        sft_mod = _load_mod("train_cloud_torch_test", "mlx/train_cloud_torch.py")
        grpo_mod = _load_mod("train_grpo_cloud_torch_test", "mlx/train_grpo_cloud_torch.py")

        sample_rows = [
            {
                "prompt": "Compute a - b.",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": [],
                "has_memory": False,
            },
            {
                "prompt": "Sum 1..=n inclusive.",
                "param_types": ["i32"],
                "result_type": "i32",
                "locals": ["i32", "i32"],
                "has_memory": False,
            },
            {
                "prompt": "Count bytes > 10.",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32"],
                "memory_pages": 1,
            },
            {
                "prompt": "Apply helpers.",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": [],
                "has_memory": False,
                "helpers": [
                    {"sig": {"params": ["i32"], "results": ["i32"]}, "body": []},
                    {"sig": {"params": ["i32", "i32"], "results": ["i32"]}, "body": []},
                ],
                "imports": [
                    {
                        "module": "env",
                        "name": "clamp",
                        "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                    }
                ],
            },
        ]
        for row in sample_rows:
            sdk_out = format_row_prompt(row, "sig_header_v1")
            sft_out = sft_mod._format_row_prompt(row, "sig_header_v1")
            grpo_out = grpo_mod._format_row_prompt(row, "sig_header_v1")
            self.assertEqual(sdk_out, sft_out)
            self.assertEqual(sdk_out, grpo_out)
            self.assertEqual(format_row_prompt(row, "none"), row["prompt"])
        self.assertTrue(
            format_sig_header_v1(
                "x", param_types=["i32"], result_type="i32", locs=["i32", "i32"]
            ).startswith("[fn(i32)->i32 loc[1..2]:i32,i32] ")
        )

    def test_v17_artrl_parser_and_rewrite_prompt(self) -> None:
        import importlib.util

        repo_root = Path(__file__).resolve().parents[3]
        spec = importlib.util.spec_from_file_location(
            "gen_v17_artrl_30b_test", repo_root / "mlx" / "gen_v17_artrl_30b.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        raw = (
            "<think>drafting</think>\n```json\n"
            '{"prompt":"XOR every byte in slice (ptr, len) with 7 and return len.",'
            '"param_types":["i32","i32"],"result_type":"i32","has_memory":true,'
            '"elem_kind":"u8","has_store":true,'
            '"rust_fn":"pub unsafe extern \\"C\\" fn solve(ptr: *mut u8, len: i32) -> i32 '
            '{ let mut i = 0; while i < len { *ptr.add(i as usize) ^= 7; i += 1; } len }"}\n```'
        )
        parsed = mod._extract_task_json(raw)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertTrue(parsed["has_memory"])
        self.assertTrue(parsed["has_store"])
        self.assertEqual(parsed["elem_kind"], "u8")

        rw_zero = mod._format_artrl_rewrite_prompt(
            {
                "bucket": "zero_fail",
                "prompt": "Two-pass slice task",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "has_memory": True,
                "elem_kind": "u8",
                "sample_fail_tokens": ["zero_l2", "local_get_1"],
            },
            0,
        )
        self.assertIn("0/8", rw_zero)
        self.assertIn("stepping-stone", rw_zero)
        rw_sat = mod._format_artrl_rewrite_prompt(
            {
                "bucket": "saturated",
                "prompt": "Add a and b",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "has_memory": False,
            },
            1,
        )
        self.assertIn("hardened frontier", rw_sat)

    def test_v18_rest_em_filter_and_linear_soup_blender(self) -> None:
        import importlib.util

        try:
            import mlx.core  # noqa: F401
        except ImportError:
            self.skipTest("MLX not installed in active interpreter")

        repo_root = Path(__file__).resolve().parents[3]

        def _load_mod(name: str, rel: str) -> Any:
            spec = importlib.util.spec_from_file_location(name, repo_root / rel)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        harvest_mod = _load_mod("harvest_v18_rest_em_test", "mlx/harvest_v18_rest_em.py")
        pool_rows = [
            {
                "prompt": "Keep task A",
                "sig_id": 0,
                "digest": "dig_keep_a",
                "cases": [{"args": [], "expect": {"type": "i32", "value": 1}}],
            },
            {
                "prompt": "keep task a",
                "sig_id": 0,
                "digest": "dig_dup",
                "cases": [{"args": [], "expect": {"type": "i32", "value": 1}}],
            },
            {
                "prompt": "Already labeled",
                "ids": [1, 2],
                "sig_id": 0,
                "digest": "dig_labeled",
                "cases": [{"args": [], "expect": {"type": "i32", "value": 1}}],
            },
            {
                "prompt": "No cases",
                "sig_id": 0,
                "digest": "dig_nocase",
                "cases": [],
            },
            {
                "prompt": "Excluded val prompt",
                "sig_id": 0,
                "digest": "dig_val",
                "cases": [{"args": [], "expect": {"type": "i32", "value": 1}}],
            },
            {
                "prompt": "Eval prompt collision",
                "sig_id": 0,
                "digest": "dig_ep",
                "cases": [{"args": [], "expect": {"type": "i32", "value": 1}}],
            },
            {
                "prompt": "Eval digest collision",
                "sig_id": 0,
                "digest": "dig_eval",
                "cases": [{"args": [], "expect": {"type": "i32", "value": 1}}],
            },
            {
                "prompt": "Raw digest collision",
                "sig_id": 1,
                "digest": "dig_raw",
                "cases": [{"args": [], "expect": {"type": "i32", "value": 1}}],
            },
            {
                "prompt": "Keep task B",
                "sig_id": 0,
                "digest": "dig_keep_b",
                "cases": [{"args": [], "expect": {"type": "i32", "value": 2}}],
            },
        ]
        selected = harvest_mod.filter_rest_em_candidates(
            pool_rows,
            forb_prompts={"eval prompt collision"},
            forb_digests={(0, "dig_eval")},
            raw_forb_digests={"dig_raw"},
            exclude_prompts={"excluded val prompt"},
            max_tasks=10,
            seed=18,
        )
        self.assertEqual(
            sorted(str(r["prompt"]) for r in selected),
            ["Keep task A", "Keep task B"],
        )

        import mlx.core as mx

        soup_mod = _load_mod("soup_native_heads_test", "mlx/soup_native_heads.py")
        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            meta = {
                "arch": "qwen25_native_wasm_head_v1",
                "d_model": "8",
                "layer_split": "2",
                "num_think_tokens": "8",
                "prompt_conditioning": "sig_header_v1",
            }
            pa = tmp / "a.safetensors"
            pb = tmp / "b.safetensors"
            pout = tmp / "soup.safetensors"
            mx.save_safetensors(
                str(pa),
                {
                    "emb_scale": mx.array([2.0], dtype=mx.float32),
                    "proj.weight": mx.array([[1.0, 3.0]], dtype=mx.float16),
                },
                metadata=meta,
            )
            mx.save_safetensors(
                str(pb),
                {
                    "emb_scale": mx.array([6.0], dtype=mx.float32),
                    "proj.weight": mx.array([[5.0, 7.0]], dtype=mx.float16),
                },
                metadata=meta,
            )
            info = soup_mod.blend_safetensors_linear(pa, pb, 0.25, pout)
            self.assertEqual(info["num_keys"], 2)
            blended, out_meta = mx.load(str(pout), return_metadata=True)
            self.assertEqual(blended["emb_scale"].dtype, mx.float32)
            self.assertEqual(blended["proj.weight"].dtype, mx.float16)
            self.assertAlmostEqual(float(blended["emb_scale"][0].item()), 3.0, places=5)
            self.assertAlmostEqual(float(blended["proj.weight"][0, 0].item()), 2.0, places=3)
            self.assertAlmostEqual(float(blended["proj.weight"][0, 1].item()), 4.0, places=3)
            self.assertEqual(out_meta["soup_alpha"], "0.250000")
            self.assertEqual(
                json.loads(out_meta["soup_parents"]), ["a.safetensors", "b.safetensors"]
            )

            pbad = tmp / "bad.safetensors"
            mx.save_safetensors(
                str(pbad),
                {
                    "emb_scale": mx.array([1.0], dtype=mx.float32),
                    "proj.weight": mx.array([[1.0, 1.0]], dtype=mx.float16),
                },
                metadata={**meta, "num_think_tokens": "4"},
            )
            with self.assertRaises(ValueError):
                soup_mod.blend_safetensors_linear(pa, pbad, 0.5, tmp / "x.safetensors")

            with self.assertRaises(ValueError):
                soup_mod.blend_safetensors_linear(pa, pb, 1.5, tmp / "x.safetensors")

    def test_v19_eval_bundle_normalization_and_flex_repulsion(self) -> None:
        import importlib.util

        try:
            import mlx.core  # noqa: F401
        except ImportError:
            self.skipTest("MLX not installed in active interpreter")

        import numpy as np

        repo_root = Path(__file__).resolve().parents[3]

        def _load_mod(name: str, rel: str) -> Any:
            spec = importlib.util.spec_from_file_location(name, repo_root / rel)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        exp_mod = _load_mod("export_eval_bundle_test", "mlx/export_eval_bundle.py")
        norm_slice = exp_mod.normalize_eval_task(
            {
                "id": "s1",
                "category": "byte_slice_read",
                "prompt": "Read first byte",
                "memory_pages": 1,
                "typed_cases": [
                    {
                        "args": [{"type": "i32", "value": 0}, {"type": "i32", "value": 2}],
                        "expect": {"type": "i32", "value": 10},
                        "memory_hex": "0a0b",
                    }
                ],
                "ref_tokens": ["local_get_0"] * 50,
            },
            kind="slice",
        )
        self.assertEqual(norm_slice["family"], "byte_slice_read")
        self.assertEqual(norm_slice["param_types"], ["i32", "i32"])
        self.assertEqual(norm_slice["result_type"], "i32")
        self.assertTrue(norm_slice["has_memory"])
        self.assertTrue(norm_slice["is_long_gt_48"])
        self.assertEqual(len(norm_slice["cases"]), 1)

        norm_algo = exp_mod.normalize_eval_task(
            {
                "id": "a1",
                "family": "iter_loops_classic",
                "prompt": "Sum 0..n",
                "param_types": ["i32"],
                "result_type": "i32",
                "locals": ["i32", "i32"],
                "hidden_cases": [
                    {
                        "args": [{"type": "i32", "value": 3}],
                        "expect": {"type": "i32", "value": 3},
                    }
                ],
                "ref_tokens": ["local_get_0", "return"],
            },
            kind="algo",
        )
        self.assertFalse(norm_algo["has_memory"])
        self.assertFalse(norm_algo["is_long_gt_48"])
        self.assertEqual(norm_algo["locals"], ["i32", "i32"])

        eval_mod = _load_mod("eval_cloud_torch_test", "mlx/eval_cloud_torch.py")
        logits = np.array([1.0, 5.0, 3.0], dtype=np.float32)
        adj = eval_mod._apply_flex_logits(
            logits,
            [0, 1, 2],
            (2,),
            1,
            {(2,): {1: 2}},
            {1: {1: 1, 2: 1}},
            2,
            flex_alpha=2.2,
            step_beta=0.25,
        )
        # Prefix count 2 => penalty 2.2 * (1 + 0.5) = 3.3, plus step beta 0.25 * (1/2) = 0.125
        self.assertAlmostEqual(float(adj[1]), 5.0 - 3.3 - 0.125, places=5)
        self.assertAlmostEqual(float(adj[2]), 3.0 - 0.125, places=5)
        self.assertAlmostEqual(float(adj[0]), 1.0, places=5)
        self.assertEqual(eval_mod._masked_argmax(np.array([1.0, 9.0]), [0, 1, 125]), 1)

    def test_v20_coprocessor_profiles_health_plan_endpoint_and_cli(self) -> None:
        import json
        import tempfile
        import threading
        import urllib.request
        from pathlib import Path

        from vectorcompiler import (
            LocalLatentRuntime,
            create_latent_http_server,
            detect_model_profile,
            load_native_wasm_head_metadata,
        )
        from vectorcompiler.cli import render_mcp_config, run_doctor

        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            for sub, cfg, want in (
                ("m15", {"hidden_size": 1536, "model_type": "qwen2"}, "1.5b"),
                ("m7", {"hidden_size": 3584, "model_type": "qwen2"}, "7b"),
                ("m14", {"hidden_size": 5120, "model_type": "qwen3"}, "14b"),
                (
                    "llama8",
                    {
                        "hidden_size": 4096,
                        "model_type": "llama",
                        "architectures": ["LlamaForCausalLM"],
                    },
                    "llama8b",
                ),
            ):
                d = td / sub
                d.mkdir()
                (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
                self.assertEqual(detect_model_profile(d), want)

            # Synthetic safetensors header for metadata check
            st_path = td / "head.safetensors"
            hdr = json.dumps(
                {
                    "__metadata__": {
                        "arch": "qwen25_native_wasm_head_v1",
                        "backbone_family": "llama",
                        "source_model": "NousResearch/Meta-Llama-3.1-8B-Instruct",
                        "d_model": "4096",
                        "layer_split": "24",
                        "n_layers": "32",
                        "vocab_size": "120",
                        "add_special_tokens": "true",
                    }
                }
            ).encode("utf-8")
            st_path.write_bytes(len(hdr).to_bytes(8, "little") + hdr)
            meta = load_native_wasm_head_metadata(st_path)
            self.assertTrue(meta["add_special_tokens"])
            self.assertEqual(meta["backbone_family"], "llama")
            self.assertEqual(meta["source_model"], "NousResearch/Meta-Llama-3.1-8B-Instruct")

        class _StubBackend:
            def __init__(self) -> None:
                self.native_head_metadata = {
                    "backbone_family": "llama",
                    "add_special_tokens": True,
                }

            def extract_hidden_states(self, prompt: str) -> list[list[float]]:
                del prompt
                return [[0.0, 0.0]]

            def close(self) -> None:
                pass

        with LocalLatentRuntime(_StubBackend()) as runtime:
            srv = create_latent_http_server(runtime, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as r:
                    health = json.loads(r.read().decode("utf-8"))
                self.assertTrue(health["ok"])
                self.assertIn("plan_module", health["capabilities"])
                self.assertEqual(health["native_head"]["backbone_family"], "llama")

                plan_body = json.dumps(
                    {
                        "plan": {
                            "export_name": "http_diamond",
                            "functions": [
                                {
                                    "name": "a",
                                    "params": ["i32", "i32"],
                                    "result": "i32",
                                    "io": "1,2->3; 4,5->9; 0,7->7",
                                },
                                {
                                    "name": "b",
                                    "params": ["i32", "i32"],
                                    "result": "i32",
                                    "io": "1,2->2; 3,4->12; 5,6->30",
                                },
                                {
                                    "name": "c",
                                    "params": ["i32", "i32"],
                                    "result": "i32",
                                    "depends_on": ["a", "b"],
                                    "io": "1,2->5; 3,4->19; 5,6->41",
                                },
                            ],
                            "end_to_end_cases": [[[1, 2], 5], [[3, 4], 19]],
                        }
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/latent/plan",
                    data=plan_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as r:
                    self.assertEqual(r.headers.get("X-VectorCompiler-Route"), "latent")
                    body = json.loads(r.read().decode("utf-8"))
                self.assertTrue(body["ok"])
                self.assertEqual(body["code_tokens_emitted"], 0)
                self.assertEqual(body["parallel_waves"], 2)
                self.assertEqual(body["e2e_passed"], 2)
            finally:
                srv.shutdown()
                srv.server_close()

        doc = run_doctor()
        self.assertTrue(doc["ok"])
        self.assertTrue(doc["wasmtime_probe_ok"])
        self.assertIn("claude mcp add manifold", render_mcp_config("claude", "/bin/manifold"))
        parsed_json_cfg = json.loads(render_mcp_config("json", "/bin/manifold"))
        self.assertEqual(parsed_json_cfg["mcpServers"]["manifold"]["args"], ["mcp"])


if __name__ == "__main__":
    unittest.main()
