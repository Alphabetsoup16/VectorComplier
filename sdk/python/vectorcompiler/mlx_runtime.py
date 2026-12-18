"""Local-LLM-first live latent compilation runtime (Apple Silicon MLX -> Manifold binary IPC)."""

from __future__ import annotations

import itertools
import json
import math
import mmap
import re
import struct
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from .client import ManifoldClient, ManifoldError, encode_slice_memory, ensure_model_asset
from .latent import LatentSession

_QWEN_PRETOK_RE = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


def _load_safetensors_file_selective(
    file_path: Path,
    *,
    keep_keys: set[str] | None = None,
    keep_predicate: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    import mlx.core as mx
    import numpy as np

    dtype_map: dict[str, tuple[str, Any]] = {
        "F32": ("<f4", None),
        "F16": ("<f2", None),
        "BF16": ("<u2", mx.bfloat16),
        "I64": ("<i8", None),
        "U64": ("<u8", None),
        "I32": ("<i4", None),
        "U32": ("<u4", None),
        "I16": ("<i2", None),
        "U16": ("<u2", None),
        "I8": ("|i1", None),
        "U8": ("|u1", None),
        "BOOL": ("|b1", None),
    }

    tensors: dict[str, Any] = {}
    with file_path.open("rb") as fh:
        file_size = fh.seek(0, 2)
        fh.seek(0)
        if file_size == 0:
            return tensors
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if file_size < 8:
                raise ValueError(f"truncated safetensors header in {file_path}")
            hdr_len = int(struct.unpack("<Q", mm[:8])[0])
            data_start = 8 + hdr_len
            if data_start > file_size:
                raise ValueError(f"invalid safetensors header length {hdr_len} in {file_path}")
            hdr = json.loads(bytes(mm[8:data_start]).decode("utf-8"))
            for key, info in hdr.items():
                if key == "__metadata__":
                    continue
                if keep_keys is not None and key not in keep_keys:
                    continue
                if keep_predicate is not None and not keep_predicate(key):
                    continue
                dt_name = str(info["dtype"])
                spec = dtype_map.get(dt_name)
                if spec is None:
                    raise ValueError(f"unsupported safetensors dtype `{dt_name}` for key `{key}`")
                np_dt_str, mlx_view_dtype = spec
                shape = tuple(int(s) for s in info["shape"])
                begin, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                n_elem = math.prod(shape)
                np_dt = np.dtype(np_dt_str)
                expected_bytes = n_elem * np_dt.itemsize
                if end - begin != expected_bytes:
                    raise ValueError(
                        f"safetensors offset mismatch for `{key}`: {end - begin} != {expected_bytes}"
                    )
                arr_np = (
                    np.frombuffer(
                        mm,
                        dtype=np_dt,
                        count=n_elem,
                        offset=data_start + begin,
                    )
                    .reshape(shape)
                    .copy()
                )
                arr_mx = mx.array(arr_np)
                if mlx_view_dtype is not None:
                    arr_mx = arr_mx.view(mlx_view_dtype)
                tensors[key] = arr_mx
            if tensors:
                mx.eval(*tensors.values())
        finally:
            mm.close()
    return tensors


def load_safetensors_selective(
    path_or_dir: str | Path,
    *,
    keep_predicate: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Load matching tensors via zero-dependency `mmap` from single or sharded `.safetensors`."""
    p = Path(path_or_dir)
    if p.is_file():
        return _load_safetensors_file_selective(p, keep_predicate=keep_predicate)

    single = p / "model.safetensors"
    if single.is_file():
        return _load_safetensors_file_selective(single, keep_predicate=keep_predicate)

    index_path = p / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"missing safetensors file or index at {p}")

    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index_data.get("weight_map") or {})
    by_shard: dict[str, set[str]] = {}
    for key, shard_name in weight_map.items():
        if keep_predicate is not None and not keep_predicate(key):
            continue
        by_shard.setdefault(str(shard_name), set()).add(str(key))

    merged: dict[str, Any] = {}
    for shard_name, keys in sorted(by_shard.items()):
        shard_path = p / shard_name
        merged.update(_load_safetensors_file_selective(shard_path, keep_keys=keys))
    return merged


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
        self._compiled_forward: Any = None
        self._last_prompt: str | None = None
        self._last_h_start: Any = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np

        cfg_path = self.model_dir / "config.json"
        w_path = self.model_dir / "model.safetensors"
        w_index = self.model_dir / "model.safetensors.index.json"
        tok_path = self.model_dir / "tokenizer.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"missing local MLX model artifact: {cfg_path}")
        if not w_path.is_file() and not w_index.is_file():
            raise FileNotFoundError(f"missing local MLX model artifact: {w_path}")
        if not tok_path.is_file():
            raise FileNotFoundError(f"missing local MLX model artifact: {tok_path}")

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
        if self._layer_end < 1:
            raise ValueError(f"layer_end must be >= 1, got {self._layer_end}")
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

        max_layer = self._layer_end

        def _keep_mid_key(key: str) -> bool:
            if key.startswith("model.embed_tokens."):
                return True
            if key.startswith("model.layers."):
                rest = key[len("model.layers.") :]
                dot = rest.find(".")
                if dot > 0 and rest[:dot].isdigit():
                    return int(rest[:dot]) < max_layer
            return False

        weights_map = load_safetensors_selective(self.model_dir, keep_predicate=_keep_mid_key)
        self._weights: dict[str, Any] = weights_map
        self._rope = nn.RoPE(self._head_dim, traditional=False, base=float(cfg["rope_theta"]))

        # Match activation dtype cleanly to quantized scales (avoids f16/bf16 mixed upcast to f32).
        ref_t = weights_map.get("model.embed_tokens.scales")
        if ref_t is None:
            ref_t = weights_map.get("model.layers.0.input_layernorm.weight")
        if ref_t is None:
            ref_t = weights_map["model.embed_tokens.weight"]
        self._act_dtype = mx.bfloat16 if ref_t.dtype == mx.bfloat16 else mx.float16
        self._embed_quantized = (
            "model.embed_tokens.scales" in weights_map
            and "model.embed_tokens.biases" in weights_map
        )

        self._mx = mx
        self._nn = nn
        self._np = np

        w_map = self._weights
        rope = self._rope
        act_dtype = self._act_dtype
        embed_quantized = self._embed_quantized
        group_size = self._group_size
        bits = self._bits
        n_heads = self._n_heads
        n_kv_heads = self._n_kv_heads
        head_dim = self._head_dim
        rms_eps = self._rms_eps
        scale = self._scale
        layer_start = self._layer_start
        layer_end = self._layer_end

        def _qlinear_fn(x: Any, prefix: str, *, with_bias: bool = False) -> Any:
            y = mx.quantized_matmul(
                x,
                w_map[f"{prefix}.weight"],
                w_map[f"{prefix}.scales"],
                w_map[f"{prefix}.biases"],
                transpose=True,
                group_size=group_size,
                bits=bits,
            )
            if with_bias and f"{prefix}.bias" in w_map:
                y = y + w_map[f"{prefix}.bias"]
            return y

        def _forward_layers(tok_ids: Any) -> tuple[Any, Any]:
            if embed_quantized:
                h = mx.dequantize(
                    w_map["model.embed_tokens.weight"][tok_ids],
                    w_map["model.embed_tokens.scales"][tok_ids],
                    w_map["model.embed_tokens.biases"][tok_ids],
                    group_size=group_size,
                    bits=bits,
                ).astype(act_dtype)
            else:
                h = w_map["model.embed_tokens.weight"][tok_ids].astype(act_dtype)

            h_start = h
            for li in range(layer_end):
                lp = f"model.layers.{li}"
                hn = mx.fast.rms_norm(h, w_map[f"{lp}.input_layernorm.weight"], rms_eps)
                q = mx.unflatten(
                    _qlinear_fn(hn, f"{lp}.self_attn.q_proj", with_bias=True),
                    -1,
                    (n_heads, head_dim),
                ).transpose(0, 2, 1, 3)
                k = mx.unflatten(
                    _qlinear_fn(hn, f"{lp}.self_attn.k_proj", with_bias=True),
                    -1,
                    (n_kv_heads, head_dim),
                ).transpose(0, 2, 1, 3)
                v = mx.unflatten(
                    _qlinear_fn(hn, f"{lp}.self_attn.v_proj", with_bias=True),
                    -1,
                    (n_kv_heads, head_dim),
                ).transpose(0, 2, 1, 3)
                q = rope(q)
                k = rope(k)
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
                att = mx.flatten(att.transpose(0, 2, 1, 3), -2, -1)
                h = h + _qlinear_fn(att, f"{lp}.self_attn.o_proj", with_bias=False)

                mn = mx.fast.rms_norm(h, w_map[f"{lp}.post_attention_layernorm.weight"], rms_eps)
                gate = nn.silu(_qlinear_fn(mn, f"{lp}.mlp.gate_proj", with_bias=False))
                up = _qlinear_fn(mn, f"{lp}.mlp.up_proj", with_bias=False)
                h = h + _qlinear_fn(gate * up, f"{lp}.mlp.down_proj", with_bias=False)
                if li == layer_start - 1:
                    h_start = h
            return h_start, h

        self._eager_forward = _forward_layers
        self._compiled_forward = mx.compile(_forward_layers, shapeless=True)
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
        for piece in _QWEN_PRETOK_RE.findall(text):
            encoded = "".join(self._byte_to_unicode[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(encoded):
                tid = self._vocab.get(tok)
                if tid is not None:
                    ids.append(int(tid))
        if not ids:
            ids.append(0)
        return ids[-self.max_enc_len :]

    def _embed_rows(self, tok_ids: Any) -> Any:
        self._ensure_loaded()
        mx = self._mx
        if self._embed_quantized:
            return mx.dequantize(
                self._weights["model.embed_tokens.weight"][tok_ids],
                self._weights["model.embed_tokens.scales"][tok_ids],
                self._weights["model.embed_tokens.biases"][tok_ids],
                group_size=self._group_size,
                bits=self._bits,
            ).astype(self._act_dtype)
        return self._weights["model.embed_tokens.weight"][tok_ids].astype(self._act_dtype)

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

    def extract_mid_pair(self, prompt: str) -> tuple[Any, Any]:
        """Extract `(H_{layer_start}, H_{layer_end})` float16 `[T, d_model]` sequences via compiled Metal."""
        self._ensure_loaded()
        mx = self._mx
        np = self._np
        ids = self._encode_prompt(prompt)
        tok_mx = mx.array([ids], dtype=mx.int32)
        h_start, h_end = self._compiled_forward(tok_mx)
        hs_f16 = h_start[0].astype(mx.float16)
        he_f16 = h_end[0].astype(mx.float16)
        mx.eval(hs_f16, he_f16)
        hs_np = np.array(hs_f16, copy=False)
        he_np = np.array(he_f16, copy=False)
        self._last_prompt = prompt
        self._last_h_start = hs_np
        return hs_np, he_np

    def cached_h_start(self, prompt: str) -> Any | None:
        """Return cached `H_{layer_start}` float16 `[T, d_model]` when `prompt` was last extracted."""
        return self._last_h_start if self._last_prompt == prompt else None

    def extract_hidden_states(self, prompt: str) -> Any:
        """Extract `H_{layer_end}` float16 sequence `[T, d_model]` cleanly via Metal."""
        _, he_np = self.extract_mid_pair(prompt)
        return he_np

    def warmup(self) -> None:
        """Load partial weights once and compile shapeless Metal kernels."""
        self._ensure_loaded()
        self.extract_hidden_states("warmup prompt")
        self.extract_hidden_states("warmup")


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
        self._session_decoder_weights = self.decoder_weights
        session_env = (
            {"MANIFOLD_DIRECT_DECODER": self.decoder_weights}
            if self.decoder_weights is not None
            else None
        )
        self._latent = LatentSession(binary=manifold_bin, env=session_env)
        self._mcp = ManifoldClient(binary=manifold_bin)

    def warmup(self) -> dict[str, Any]:
        """Warm local Metal kernels and persistent `manifold latent-server` before traffic."""
        ping_info = self._latent.ping()
        warm_fn = getattr(self.backend, "warmup", None)
        if callable(warm_fn):
            warm_fn()
        return ping_info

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
        eff_adapter = (
            None if self.decoder_weights == self._session_decoder_weights else self.decoder_weights
        )
        synth_resp = self._latent.synth(
            hidden,
            dtype="f16",
            adapter_weights=eff_adapter,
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
                adapter_weights=eff_adapter,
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
