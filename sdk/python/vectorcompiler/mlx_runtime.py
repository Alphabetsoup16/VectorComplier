"""Local-LLM-first live latent compilation runtime (Apple Silicon MLX -> Manifold binary IPC)."""

from __future__ import annotations

import itertools
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Protocol

from .client import ManifoldClient, ManifoldError, encode_slice_memory, ensure_model_asset
from .latent import LatentSession


class ResidualExtractor(Protocol):
    """Protocol implemented by local LLM backends exposing hidden-state sequences."""

    def extract_hidden_states(self, prompt: str) -> Any:
        """Return a `[T, d_in]` residual-stream matrix for `prompt`."""
        ...


class MlxQwenResidualBackend:
    """Lazy-loading pure-MLX backend for Qwen2.5-Coder 4-bit residual extraction (+ Turn-2 LoRA)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        layer_start: int | None = None,
        layer_end: int | None = None,
        max_enc_len: int = 64,
        feedback_proj_weights: str | Path | None = None,
        lora_weights: str | Path | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.max_enc_len = max_enc_len
        self.feedback_proj_weights = (
            Path(feedback_proj_weights) if feedback_proj_weights is not None else None
        )
        self.lora_weights = Path(lora_weights) if lora_weights is not None else None
        self._layer_start = layer_start
        self._layer_end = layer_end
        self._loaded = False
        self._ext: Any = None
        self._mx: Any = None
        self._np: Any = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np

        cfg_path = self.model_dir / "config.json"
        w_path = self.model_dir / "model.safetensors"
        tok_path = self.model_dir / "tokenizer.json"
        for p in (cfg_path, w_path, tok_path):
            if not p.is_file():
                raise FileNotFoundError(f"missing local MLX model artifact: {p}")

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        qcfg = cfg.get("quantization", {"group_size": 64, "bits": 4})
        self._group_size = int(qcfg.get("group_size", 64))
        self._bits = int(qcfg.get("bits", 4))
        self._d_model = int(cfg["hidden_size"])
        self._n_layers = int(cfg["num_hidden_layers"])
        self._n_heads = int(cfg["num_attention_heads"])
        self._n_kv_heads = int(cfg["num_key_value_heads"])
        self._head_dim = self._d_model // self._n_heads
        self._rms_eps = float(cfg["rms_norm_eps"])
        self._scale = 1.0 / math.sqrt(float(self._head_dim))
        self._layer_end = self._layer_end if self._layer_end is not None else (self._n_layers // 2)
        self._layer_start = (
            self._layer_start if self._layer_start is not None else max(0, self._layer_end - 4)
        )

        tok_data = json.loads(tok_path.read_text(encoding="utf-8"))
        vocab = tok_data["model"]["vocab"]
        merges_raw = tok_data["model"]["merges"]
        self._vocab: dict[str, int] = dict(vocab)
        self._merges: dict[tuple[str, str], int] = {}
        for rank, entry in enumerate(merges_raw):
            parts = entry.split(" ") if isinstance(entry, str) else list(entry)
            if len(parts) == 2:
                self._merges[(parts[0], parts[1])] = rank
        self._byte_to_unicode = self._bytes_to_unicode()
        self._bpe_cache: dict[str, list[str]] = {}

        loaded = mx.load(str(w_path))
        weights_map = loaded[0] if isinstance(loaded, tuple) else loaded
        assert isinstance(weights_map, dict)
        self._weights: dict[str, Any] = weights_map
        self._rope = nn.RoPE(self._head_dim, traditional=False, base=float(cfg["rope_theta"]))
        self._embed_dequant = mx.dequantize(
            self._weights["model.embed_tokens.weight"],
            self._weights["model.embed_tokens.scales"],
            self._weights["model.embed_tokens.biases"],
            group_size=self._group_size,
            bits=self._bits,
        ).astype(mx.float16)
        mx.eval(self._embed_dequant)
        self._mx = mx
        self._nn = nn
        self._np = np
        self._loaded = True

    @staticmethod
    def _bytes_to_unicode() -> dict[int, str]:
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return {b: chr(c) for b, c in zip(bs, cs, strict=True)}

    def _bpe(self, token: str) -> list[str]:
        if token in self._bpe_cache:
            return self._bpe_cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return list(word)
        while True:
            best_pair: tuple[str, str] | None = None
            best_rank = 10**9
            for a, b in itertools.pairwise(word):
                rk = self._merges.get((a, b))
                if rk is not None and rk < best_rank:
                    best_rank = rk
                    best_pair = (a, b)
            if best_pair is None:
                break
            first, second = best_pair
            merged: list[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = tuple(merged)
            if len(word) == 1:
                break
        res = list(word)
        self._bpe_cache[token] = res
        return res

    def _encode_prompt(self, text: str) -> list[int]:
        ids: list[int] = []
        pat = re.compile(
            r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
        )
        for piece in pat.findall(text):
            encoded = "".join(self._byte_to_unicode[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(encoded):
                tid = self._vocab.get(tok)
                if tid is not None:
                    ids.append(int(tid))
        if not ids:
            ids.append(0)
        return ids[-self.max_enc_len :]

    def _qlinear(self, x: Any, prefix: str, *, with_bias: bool = False) -> Any:
        y = self._mx.quantized_matmul(
            x,
            self._weights[f"{prefix}.weight"],
            self._weights[f"{prefix}.scales"],
            self._weights[f"{prefix}.biases"],
            transpose=True,
            group_size=self._group_size,
            bits=self._bits,
        )
        if with_bias and f"{prefix}.bias" in self._weights:
            y = y + self._weights[f"{prefix}.bias"]
        return y

    def extract_hidden_states(self, prompt: str) -> Any:
        """Extract `H_{layer_end}` float16 sequence `[T, d_model]` cleanly via Metal."""
        self._ensure_loaded()
        mx = self._mx
        nn = self._nn
        np = self._np
        ids = self._encode_prompt(prompt)
        t = len(ids)
        causal = mx.triu(mx.full((t, t), -60000.0, dtype=mx.float16), k=1)[None, None, :, :]
        h = self._embed_dequant[mx.array([ids], dtype=mx.int32)]
        assert self._layer_end is not None
        for li in range(self._layer_end):
            lp = f"model.layers.{li}"
            hn = mx.fast.rms_norm(h, self._weights[f"{lp}.input_layernorm.weight"], self._rms_eps)
            q = (
                self._qlinear(hn, f"{lp}.self_attn.q_proj", with_bias=True)
                .reshape(1, t, self._n_heads, self._head_dim)
                .transpose(0, 2, 1, 3)
            )
            k = (
                self._qlinear(hn, f"{lp}.self_attn.k_proj", with_bias=True)
                .reshape(1, t, self._n_kv_heads, self._head_dim)
                .transpose(0, 2, 1, 3)
            )
            v = (
                self._qlinear(hn, f"{lp}.self_attn.v_proj", with_bias=True)
                .reshape(1, t, self._n_kv_heads, self._head_dim)
                .transpose(0, 2, 1, 3)
            )
            q = self._rope(q)
            k = self._rope(k)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=self._scale, mask=causal)
            att = att.transpose(0, 2, 1, 3).reshape(1, t, self._d_model)
            h = h + self._qlinear(att, f"{lp}.self_attn.o_proj", with_bias=False)

            mn = mx.fast.rms_norm(
                h, self._weights[f"{lp}.post_attention_layernorm.weight"], self._rms_eps
            )
            gate = nn.silu(self._qlinear(mn, f"{lp}.mlp.gate_proj", with_bias=False))
            up = self._qlinear(mn, f"{lp}.mlp.up_proj", with_bias=False)
            h = h + self._qlinear(gate * up, f"{lp}.mlp.down_proj", with_bias=False)
        mx.eval(h)
        return np.asarray(h[0].tolist(), dtype=np.float16)


class LocalLatentRuntime:
    """In-process local LLM residual extractor + persistent binary `LatentSession` + `ManifoldClient`."""

    def __init__(
        self,
        backend: ResidualExtractor,
        *,
        decoder_weights: str | Path | None = None,
        manifold_bin: str | Path | None = None,
        auto_download_models: bool = False,
        turn2_fn: Any = None,
    ) -> None:
        self.backend = backend
        self._turn2_fn = turn2_fn
        if decoder_weights is not None:
            self.decoder_weights: str | None = str(decoder_weights)
        elif auto_download_models:
            self.decoder_weights = str(
                ensure_model_asset("direct_latent_decoder_v1.safetensors", download=True)
            )
        else:
            self.decoder_weights = None
        self._latent = LatentSession(binary=manifold_bin)
        self._mcp = ManifoldClient(binary=manifold_bin)

    def __enter__(self) -> LocalLatentRuntime:
        self._latent.__enter__()
        self._mcp.__enter__()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._latent.__exit__(exc_type, exc, tb)
        self._mcp.__exit__(exc_type, exc, tb)

    def close(self) -> None:
        self._latent.close()
        self._mcp.close()

    def compile_from_prompt(
        self,
        prompt: str,
        *,
        param_types: list[str] | None = None,
        result_type: str | None = None,
        typed_cases: list[dict[str, Any]] | None = None,
        slice_input: tuple[list[int] | list[float], str] | None = None,
        locals: list[str] | None = None,
        memory_pages: int | None = None,
        effort: str = "fast",
        budget_ms: int = 3000,
        decompile: str | None = None,
        emit_component: bool = False,
        verify_component: bool = False,
        package: str = "vectorcompiler:local@0.6.0",
        interface: str = "exports",
        slice_params: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Compile natural-language prompt directly from local LLM hidden states to verified Wasm."""
        if not prompt.strip():
            raise ManifoldError("`prompt` must be a non-empty string")

        t0 = time.perf_counter()
        hidden = self.backend.extract_hidden_states(prompt)
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        eff_cases = list(typed_cases) if typed_cases is not None else None
        if slice_input is not None and eff_cases is None:
            values, elem_kind = slice_input
            mem_hex, sargs = encode_slice_memory(values, elem_kind)
            eff_cases = [
                {
                    "args": sargs,
                    "expect": {"type": result_type or "i32", "value": 0},
                    "memory_hex": mem_hex,
                }
            ]

        t1 = time.perf_counter()
        synth_resp = self._latent.synth(
            hidden,
            dtype="f16",
            adapter_weights=self.decoder_weights,
            param_types=param_types,
            result_type=result_type,
            typed_cases=eff_cases,
            locals=locals,
            memory_pages=memory_pages,
            effort=effort,
            budget_ms=budget_ms,
            decompile=decompile,
        )
        res = synth_resp.get("result") or {}
        turn2_used = False

        # Optional custom in-LLM Turn-2 hook if Turn-1 missed public `typed_cases`.
        if self._turn2_fn is not None and eff_cases and not res.get("solved_cases"):
            turn2_used = True
            h_turn2 = self._turn2_fn(prompt, hidden, res, eff_cases)
            synth_resp = self._latent.synth(
                h_turn2,
                dtype="f16",
                adapter_weights=self.decoder_weights,
                param_types=param_types,
                result_type=result_type,
                typed_cases=eff_cases,
                locals=locals,
                memory_pages=memory_pages,
                effort=effort,
                budget_ms=budget_ms,
                decompile=decompile,
            )
            res = synth_resp.get("result") or {}

        manifold_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        comp_info: dict[str, Any] | None = None
        if emit_component and isinstance(res.get("module"), dict):
            comp_info = self._mcp.emit_component(
                ir=res["module"],
                package=package,
                interface=interface,
                slice_params=slice_params,
                verify_component=verify_component,
            )

        out: dict[str, Any] = {
            "ok": bool(res.get("ok", False)),
            "module": res.get("module"),
            "wasm_bytes": res.get("wasm_bytes"),
            "ir_sha256": res.get("ir_sha256"),
            "link_strategy": res.get("link_strategy"),
            "solved_cases": res.get("solved_cases"),
            "decompile": res.get("decompiled"),
            "telemetry": {
                "llm_ms": llm_ms,
                "manifold_ms": manifold_ms,
                "turn2_used": turn2_used,
                "code_tokens_emitted": 0,
            },
        }
        if comp_info is not None:
            out["component"] = comp_info
        return out
